import datetime as dt
import math
import os
import random

import torch

import matcha.utils.monotonic_align as monotonic_align  # pylint: disable=consider-using-from-import
from matcha import utils
from matcha.models.baselightningmodule import BaseLightningClass
from matcha.models.components.duration_predictors import build_duration_fm
from matcha.models.components.flow_matching import CFM
from matcha.models.components.text_encoder import TextEncoder
from matcha.utils.model import (
    denormalize,
    duration_loss,
    fix_len_compatibility,
    generate_path,
    sequence_mask,
)

log = utils.get_pylogger(__name__)


def _proj_w_unused_under_d1(module, args):
    """D1 (THESIS sign-off condition 1b): ``proj_w`` stays built under D1 but is never called; a call raises."""
    raise RuntimeError("D1: the deterministic duration predictor proj_w must not be called (the D1 head replaces it)")


def _refuse_multi_process_under_d1():
    """D1 (THESIS sign-off condition 1c, D1 brief §3.2): training is one process. ``proj_w`` stays built and gets no
    gradient, which DDP would reject (or need ``find_unused_parameters``, which nobody chose): stop instead, so that
    THESIS is asked first. ``WORLD_SIZE`` is what ``torchrun`` and ``accelerate launch`` set."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world = max(world, torch.distributed.get_world_size())
    if world > 1:
        raise RuntimeError(f"D1 trains in one process (D1 brief §3.2, THESIS condition 1c); world size is {world}")


def mas_log_prior(mu_x, y, n_feats):
    """Gaussian log-likelihood of every mel frame under every text token's mean, the MAS score.

    mu_x: (B, C_mel, T_text); y: (B, C_mel, T_mel); returns (B, T_text, T_mel), fp32.

    fp32 island (audit C2): under CUDA fp16 autocast the two matmuls ran in fp16, so ``y_square`` and
    ``y_mu_double`` were rounded to fp16 (the sum was fp32 only by type promotion with ``mu_square``) and
    near-tied alignment paths could flip. Autocast is off here and the inputs are fp32. In fp32 the ops, their
    order and the values are unchanged (``.float()`` of an fp32 tensor returns it as is).
    """
    with torch.autocast(device_type=mu_x.device.type, enabled=False):
        mu_x, y = mu_x.float(), y.float()
        const = -0.5 * math.log(2 * math.pi) * n_feats
        factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
        y_square = torch.matmul(factor.transpose(1, 2), y**2)
        y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
        mu_square = torch.sum(factor * (mu_x**2), 1).unsqueeze(-1)
        return y_square - y_mu_double + mu_square + const


class MatchaTTS(BaseLightningClass):  # 🍵
    def __init__(
        self,
        n_vocab,
        n_spks,
        spk_emb_dim,
        n_feats,
        encoder,
        decoder,
        cfm,
        data_statistics,
        out_size,
        optimizer=None,
        scheduler=None,
        prior_loss=True,
        use_precomputed_durations=False,
        n_stress=0,
        word_features=None,
        dp_stress=None,
        duration_predictor=None,
    ):
        super().__init__()

        self.save_hyperparameters(logger=False)
        # H3.1 B1: ``word_features`` is ``model.word_features`` (matcha.engine_config.WordFeaturesModel); None or
        # dim 0 (every other arm) adds nothing.
        # S5: ``dp_stress`` is ``model.dp_stress`` plus the derived ``seed`` (matcha.adapter.dp_stress_seed), or None
        # (every other arm): ``stress`` ids then go to the duration predictor only, and the encoder gets none.
        # D1: ``duration_predictor`` is ``model.duration_predictor`` plus the derived ``seed``
        # (matcha.adapter.d1_init_seed), or None (every other arm, and then nothing below changes): see the end.
        wf = dict(word_features or {})
        word_dim = int(wf.get("dim", 0))
        if word_dim > 0:
            width = encoder.encoder_params.n_channels + (spk_emb_dim if n_spks > 1 else 0)
            spec = (wf.get("fuse"), wf.get("init"), wf.get("bias"), wf.get("hidden"))
            if spec != ("output_add_dp", "zeros_no_rng", False, width):
                need = f"fuse output_add_dp, init zeros_no_rng, no bias, hidden {width}"
                raise ValueError(f"word_features {wf}: needs {need}")

        self.n_vocab = n_vocab
        self.n_spks = n_spks
        self.spk_emb_dim = spk_emb_dim
        self.n_feats = n_feats
        self.out_size = out_size
        self.prior_loss = prior_loss
        self.use_precomputed_durations = use_precomputed_durations

        if n_spks > 1:
            self.spk_emb = torch.nn.Embedding(n_spks, spk_emb_dim)

        self.encoder = TextEncoder(
            encoder.encoder_type,
            encoder.encoder_params,
            encoder.duration_predictor_params,
            n_vocab,
            n_spks,
            spk_emb_dim,
            n_stress,
            word_dim=word_dim,
            word_dropout=float(wf.get("dropout", 0.0)) if word_dim > 0 else 0.0,
            dp_stress=(
                None if dp_stress is None else (int(dp_stress["n"]), int(dp_stress["dim"]), int(dp_stress["seed"]))
            ),
        )
        self.dp_stress = dp_stress is not None

        self.decoder = CFM(
            in_channels=2 * encoder.encoder_params.n_feats,
            out_channel=encoder.encoder_params.n_feats,
            cfm_params=cfm,
            decoder_params=decoder,
            n_spks=n_spks,
            spk_emb_dim=spk_emb_dim,
        )

        self.update_data_statistics(data_statistics)

        # D1 (research/35 §4, D1 brief §3.2): the OT-CFM duration head, built last and only under D1, its default
        # inits drawn from the derived seed inside fork_rng, so every module above initialises exactly as R1-spk's
        # (gate D0b). proj_w stays built (same init draws) but is never called: a forward pre-hook raises.
        self.dur_fm = None
        if duration_predictor is not None:
            _refuse_multi_process_under_d1()
            dp = dict(duration_predictor)
            if dp.pop("name", None) != "flow_matching":
                raise ValueError(f"duration_predictor {duration_predictor}: name must be flow_matching")
            in_channels = encoder.encoder_params.n_channels + (spk_emb_dim if n_spks > 1 else 0)
            if dp_stress is not None:  # D1+S5: the stress embedding joins the head's condition
                in_channels += int(dp_stress["dim"])
            if "seed" not in dp:  # only MatchaAdapter.build_model adds it; the configs have no seed key
                raise ValueError(
                    "duration_predictor needs its init seed, matcha.adapter.d1_init_seed(run seed): build the model "
                    "with MatchaAdapter.build_model"
                )
            self.dur_fm = build_duration_fm(int(dp.pop("seed")), in_channels=in_channels, **dp)
            self.encoder.proj_w.register_forward_pre_hook(_proj_w_unused_under_d1)

    def _encode(self, x, x_lengths, spks, stress, word_feats, word_idx):
        """The text encoder, with ``stress`` routed: S5 gives the ids to the duration predictor only; every other arm
        passes them to the encoder as before. Returns (mu_x, logw, x_mask, cond): every arm but D1 gets the encoder's
        own ``logw`` and ``cond`` None; D1 gets ``logw`` None and ``cond``, the D1 head's condition (the encoder's
        detached duration-predictor input, with S5's stress embedding under D1+S5), and proj_w is not called."""
        d1 = {} if self.dur_fm is None else {"return_dp_input": True}
        if self.dp_stress:
            out = self.encoder(x, x_lengths, spks, None, word_feats, word_idx, dp_stress=stress, **d1)
        else:
            out = self.encoder(x, x_lengths, spks, stress, word_feats, word_idx, **d1)
        if self.dur_fm is None:
            return (*out, None)
        mu_x, cond, x_mask = out
        return mu_x, None, x_mask, cond

    @torch.inference_mode()
    def synthesise(
        self,
        x,
        x_lengths,
        n_timesteps,
        temperature=1.0,
        spks=None,
        length_scale=1.0,
        stress=None,
        generator=None,
        word_feats=None,
        word_idx=None,
        dur_generator=None,
    ):
        """
        Generates mel-spectrogram from text. Returns:
            1. encoder outputs
            2. decoder outputs
            3. generated alignment

        Args:
            x (torch.Tensor): batch of texts, converted to a tensor with phoneme embedding ids.
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): lengths of texts in batch.
                shape: (batch_size,)
            n_timesteps (int): number of steps to use for reverse diffusion in decoder.
            temperature (float, optional): controls variance of terminal distribution.
            spks (bool, optional): speaker ids.
                shape: (batch_size,)
            length_scale (float, optional): controls speech pace.
                Increase value to slow down generated speech and vice versa.
            generator (torch.Generator, optional): inference only; the decoder's noise comes from it (drawn on
                the CPU in float32) instead of the global RNG. None (the default) is unchanged.
            word_feats, word_idx (torch.Tensor, optional): H3.1 word features (B, max_words + 1, dim) with the zero
                row 0, and each token's row (B, max_text_length); required exactly when the model has them.
            dur_generator (torch.Generator): D1 only, and required there: the D1 head's noise comes from it (drawn on
                the CPU in float32), never from the global RNG; the decoder's noise still comes from ``generator``.
                Refused for every other arm.

        Returns:
            dict: {
                "encoder_outputs": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Average mel spectrogram generated by the encoder
                "decoder_outputs": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Refined mel spectrogram improved by the CFM
                "attn": torch.Tensor, shape: (batch_size, max_text_length, max_mel_length),
                # Alignment map between text and mel spectrogram
                "mel": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Denormalized mel spectrogram
                "mel_lengths": torch.Tensor, shape: (batch_size,),
                # Lengths of mel spectrograms
                "rtf": float,
                # Real-time factor
            }
        """
        # For RTF computation
        t = dt.datetime.now()

        if self.n_spks > 1:
            # Get speaker embedding
            spks = self.spk_emb(spks.long())

        if (dur_generator is None) != (self.dur_fm is None):
            raise ValueError(
                "D1 synthesis needs dur_generator (the duration head's noise)"
                if self.dur_fm is not None
                else "this model has no D1 duration head; got dur_generator"
            )

        # Get encoder_outputs `mu_x` and log-scaled token durations `logw`
        mu_x, logw, x_mask, cond = self._encode(x, x_lengths, spks, stress, word_feats, word_idx)
        if self.dur_fm is not None:  # D1: sampled log-durations, from the head's own generator
            logw = self.dur_fm(cond, x_mask, dur_generator)

        w = torch.exp(logw) * x_mask
        w_ceil = torch.ceil(w) * length_scale
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_max_length = y_lengths.max()
        y_max_length_ = fix_len_compatibility(y_max_length)

        # Using obtained durations `w` construct alignment map `attn`
        y_mask = sequence_mask(y_lengths, y_max_length_).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        attn = generate_path(w_ceil.squeeze(1), attn_mask.squeeze(1)).unsqueeze(1)

        # Align encoded text and get mu_y
        mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2))
        mu_y = mu_y.transpose(1, 2)
        encoder_outputs = mu_y[:, :, :y_max_length]

        # Generate sample tracing the probability flow
        decoder_outputs = self.decoder(mu_y, y_mask, n_timesteps, temperature, spks, generator=generator)
        decoder_outputs = decoder_outputs[:, :, :y_max_length]

        t = (dt.datetime.now() - t).total_seconds()
        rtf = t * 22050 / (decoder_outputs.shape[-1] * 256)

        return {
            "encoder_outputs": encoder_outputs,
            "decoder_outputs": decoder_outputs,
            "attn": attn[:, :, :y_max_length],
            "mel": denormalize(decoder_outputs, self.mel_mean, self.mel_std),
            "mel_lengths": y_lengths,
            "rtf": rtf,
        }

    def forward(
        self,
        x,
        x_lengths,
        y,
        y_lengths,
        spks=None,
        out_size=None,
        cond=None,
        durations=None,
        stress=None,
        word_feats=None,
        word_idx=None,
    ):
        """
        Computes 3 losses:
            1. duration loss: loss between predicted token durations and those extracted by Monotonic Alignment
               Search (MAS).
            2. prior loss: loss between mel-spectrogram and encoder outputs.
            3. flow matching loss: loss between mel-spectrogram and decoder outputs.

        Args:
            x (torch.Tensor): batch of texts, converted to a tensor with phoneme embedding ids.
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): lengths of texts in batch.
                shape: (batch_size,)
            y (torch.Tensor): batch of corresponding mel-spectrograms.
                shape: (batch_size, n_feats, max_mel_length)
            y_lengths (torch.Tensor): lengths of mel-spectrograms in batch.
                shape: (batch_size,)
            out_size (int, optional): length (in mel's sampling rate) of segment to cut, on which decoder will be
                trained.
                Should be divisible by 2^{num of UNet downsamplings}. Needed to increase batch size.
            spks (torch.Tensor, optional): speaker ids.
                shape: (batch_size,)
            word_feats, word_idx (torch.Tensor, optional): H3.1 word features, as in ``synthesise``.
        """
        if self.n_spks > 1:
            # Get speaker embedding
            spks = self.spk_emb(spks)

        # Get encoder_outputs `mu_x` and log-scaled token durations `logw` (D1: the head's condition `cond` instead)
        mu_x, logw, x_mask, cond = self._encode(x, x_lengths, spks, stress, word_feats, word_idx)
        y_max_length = y.shape[-1]

        y_mask = sequence_mask(y_lengths, y_max_length).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)

        if self.use_precomputed_durations:
            attn = generate_path(durations.squeeze(1), attn_mask.squeeze(1))
        else:
            # Use MAS to find most likely alignment `attn` between text and mel-spectrogram
            with torch.no_grad():
                log_prior = mas_log_prior(mu_x, y, self.n_feats)
                attn = monotonic_align.maximum_path(log_prior, attn_mask.squeeze(1))
                attn = attn.detach()  # b, t_text, T_mel

        # Compute loss between predicted log-scaled durations and those obtained from MAS
        # refered to as prior loss in the paper
        logw_ = torch.log(1e-8 + torch.sum(attn.unsqueeze(1), -1)) * x_mask
        if self.dur_fm is None:
            dur_loss = duration_loss(logw, logw_, x_lengths)
        else:  # D1: the OT-CFM loss replaces it, weight 1 (draws t and z from the global RNG)
            dur_loss = self.dur_fm.compute_loss(logw_, cond, x_mask)

        # Cut a small segment of mel-spectrogram in order to increase batch size
        #   - "Hack" taken from Grad-TTS, in case of Grad-TTS, we cannot train batch size 32 on a 24GB GPU without it
        #   - Do not need this hack for Matcha-TTS, but it works with it as well
        # Audit C3b: no change; this crop is dead code for the Round arms (configs/model/matcha.yaml out_size: null).
        if not isinstance(out_size, type(None)):
            max_offset = (y_lengths - out_size).clamp(0)
            offset_ranges = list(zip([0] * max_offset.shape[0], max_offset.cpu().numpy(), strict=False))
            out_offset = torch.LongTensor(
                [torch.tensor(random.choice(range(start, end)) if end > start else 0) for start, end in offset_ranges]
            ).to(y_lengths)
            attn_cut = torch.zeros(attn.shape[0], attn.shape[1], out_size, dtype=attn.dtype, device=attn.device)
            y_cut = torch.zeros(y.shape[0], self.n_feats, out_size, dtype=y.dtype, device=y.device)

            y_cut_lengths = []
            for i, (y_, out_offset_) in enumerate(zip(y, out_offset, strict=False)):
                y_cut_length = out_size + (y_lengths[i] - out_size).clamp(None, 0)
                y_cut_lengths.append(y_cut_length)
                cut_lower, cut_upper = out_offset_, out_offset_ + y_cut_length
                y_cut[i, :, :y_cut_length] = y_[:, cut_lower:cut_upper]
                attn_cut[i, :, :y_cut_length] = attn[i, :, cut_lower:cut_upper]

            y_cut_lengths = torch.LongTensor(y_cut_lengths)
            y_cut_mask = sequence_mask(y_cut_lengths).unsqueeze(1).to(y_mask)

            attn = attn_cut
            y = y_cut
            y_mask = y_cut_mask

        # Align encoded text with mel-spectrogram and get mu_y segment
        mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2))
        mu_y = mu_y.transpose(1, 2)

        # Compute loss of the decoder
        diff_loss, _ = self.decoder.compute_loss(x1=y, mask=y_mask, mu=mu_y, spks=spks, cond=cond)

        if self.prior_loss:
            prior_loss = torch.sum(0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask)
            prior_loss = prior_loss / (torch.sum(y_mask) * self.n_feats)
        else:
            prior_loss = 0

        return dur_loss, prior_loss, diff_loss, attn
