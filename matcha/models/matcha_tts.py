import datetime as dt
import math
import random

import torch
import torch.nn.functional as F

import matcha.utils.monotonic_align as monotonic_align  # pylint: disable=consider-using-from-import
from matcha import utils
from matcha.arm_cells import (
    NO_SPK_CROP,
    NO_SPK_D1_CELL,
    NO_SPK_H31_CELL,
    NO_SPK_M1_CELL,
    NO_SPK_S2_CELL,
    NO_SPK_S5_CELL,
)
from matcha.models.baselightningmodule import BaseLightningClass
from matcha.models.components.duration_predictors import build_duration_fm
from matcha.models.components.flow_matching import CFM, check_sfm_alpha
from matcha.models.components.text_encoder import TextEncoder
from matcha.utils.model import (
    denormalize,
    duration_loss,
    fix_len_compatibility,
    generate_path,
    sequence_mask,
)

log = utils.get_pylogger(__name__)

SFM_MODES = ("sfm", "abl")  # M1 (shallow flow matching) and M1-abl (its ablated control), M1 brief §2.1


def _proj_w_unused_under_d1(module, args):
    """D1 (THESIS sign-off condition 1b): ``proj_w`` stays built under D1 but is never called; a call raises."""
    raise RuntimeError("D1: the deterministic duration predictor proj_w must not be called (the D1 head replaces it)")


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
        sfm=None,
        spk_enc=None,
    ):
        super().__init__()
        if duration_predictor is not None and sfm is not None:  # the D1 x M1 merge: two arms, never one model
            raise ValueError("D1 (duration_predictor) and M1 (sfm) are separate arms: a model takes one, not both")
        # the D1 x M1 x SPK merge: SPK has no cell with D1 or M1 (SPK brief §2 and §3.5; research/35 §7)
        if spk_enc is not None and duration_predictor is not None:
            raise ValueError(f"SPK (spk_enc) with D1 (duration_predictor): {NO_SPK_D1_CELL}")
        if spk_enc is not None and sfm is not None:
            raise ValueError(f"SPK (spk_enc) with M1 (sfm): {NO_SPK_M1_CELL}")
        # ... and none with S2, S5 or H3.1, nor a decoder crop (SPK brief §3.5; REVIEW collab/review fe92669): refused
        # here too, not only by the config
        if spk_enc is not None:
            spk_word_dim = int(dict(word_features or {}).get("dim", 0))
            if n_stress > 0:
                raise ValueError(f"SPK (spk_enc) with S2 stress ids (n_stress {n_stress}): {NO_SPK_S2_CELL}")
            if dp_stress is not None:
                raise ValueError(f"SPK (spk_enc) with S5 (dp_stress): {NO_SPK_S5_CELL}")
            if spk_word_dim > 0:
                raise ValueError(f"SPK (spk_enc) with H3.1 word features (dim {spk_word_dim}): {NO_SPK_H31_CELL}")
            if out_size is not None:
                raise ValueError(f"SPK (spk_enc) with out_size {out_size}: {NO_SPK_CROP}")

        self.save_hyperparameters(logger=False)
        # H3.1 B1: ``word_features`` is ``model.word_features`` (matcha.engine_config.WordFeaturesModel); None or
        # dim 0 (every other arm) adds nothing.
        # S5: ``dp_stress`` is ``model.dp_stress`` plus the derived ``seed`` (matcha.adapter.dp_stress_seed), or None
        # (every other arm): ``stress`` ids then go to the duration predictor only, and the encoder gets none.
        # D1: ``duration_predictor`` is ``model.duration_predictor`` plus the derived ``seed``
        # (matcha.adapter.d1_init_seed), or None (every other arm, and then nothing below changes): see the end.
        # M1: ``sfm`` is ``model.sfm`` plus the derived ``seed`` (matcha.adapter.m1_init_seed), or None (every other
        # arm, and then nothing below changes): see the end.
        # SPK: ``spk_enc`` is ``model.spk_enc`` plus the derived ``seed`` (matcha.adapter.spk_init_seed), or None (every
        # other arm, and then nothing below changes): see the end.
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
            dp = dict(duration_predictor)
            if dp.pop("name", None) != "flow_matching":
                raise ValueError(f"duration_predictor {duration_predictor}: name must be flow_matching")
            # the head's condition is exactly proj_w's input: x_dp (speaker channels included), plus S5's stress
            # embedding under D1+S5
            in_channels, extra_channels = self.encoder.proj_w.in_channels, self.encoder.proj_w.extra_channels
            if "seed" not in dp:  # only MatchaAdapter.build_model adds it; the configs have no seed key
                raise ValueError(
                    "duration_predictor needs its init seed, matcha.adapter.d1_init_seed(run seed): build the model "
                    "with MatchaAdapter.build_model"
                )
            # D1+S5 (THESIS ruling B, research/35 §4.2): the head at D1's width plus a zero conv_1_extra for the stress
            # channels, so at the same seed it is bitwise the D1 head at init
            self.dur_fm = build_duration_fm(
                dp.pop("seed"), in_channels=in_channels, extra_channels=extra_channels, **dp
            )
            self.encoder.proj_w.register_forward_pre_hook(_proj_w_unused_under_d1)

        # M1 / M1-abl (docs/collab/contract/M1-brief.md §3.2, signed by THESIS): shallow flow matching after Yang et
        # al. (arXiv:2505.12226; ydqmkkx/ShallowFlowMatching-TTS 4b8b06d). The last encoder layer runs at frame rate,
        # MAS and the prior use proj_m on the 5-layer output, the duration predictor its detached copy, and the heads
        # proj_mu (the coarse mel X_g) and proj_sfm (X_h, t_hat, log sigma2_hat) are built here, last, from the
        # derived seed inside fork_rng, so every module above initialises exactly as R1-spk's (gate D0b). The decoder
        # keeps R1-spk's width: M1 feeds zeros in its mu slot, M1-abl the head's X_h.
        self.sfm = None
        if sfm is not None:
            cfg = dict(sfm)
            mode = cfg.get("mode")
            if mode not in SFM_MODES:
                raise ValueError(f"sfm {sfm}: mode must be one of {SFM_MODES}")
            if out_size is not None:  # stress ids, dp_stress and word features: add_sfm_heads refuses them
                raise ValueError("M1 (sfm) refuses out_size (a crop; M1 brief §3.3)")
            if "seed" not in cfg:  # only MatchaAdapter.build_model adds it; the configs have no seed key
                raise ValueError(
                    "sfm needs its init seed, matcha.adapter.m1_init_seed(run seed): build the model with "
                    "MatchaAdapter.build_model"
                )
            self.encoder.add_sfm_heads(
                cfg["seed"], int(cfg["head_filter_channels"]), int(cfg["head_kernel_size"]),
                float(cfg["head_p_dropout"]), smoothing_layers=int(cfg["smoothing_layers"]),
            )  # fmt: skip
            self.sfm = mode

        # SPK (research/35 §7, SPK brief §3.2): built last and only under SPK, so every module above initialises
        # exactly as R1-spk's, spk_emb included (gate D0b; spk_emb stays built and unused). The table of reference
        # embeddings (base: the per-speaker renormalised train means; adaptation: + ē_K) is a persistent fp32 buffer
        # filled by the adapter, drawing nothing; P is nn.Linear's default init drawn from the derived seed inside
        # fork_rng; C's residual R is zero and draws nothing.
        self.spk_mode = None
        if spk_enc is not None:
            se = dict(spk_enc)
            if n_spks <= 1:
                raise ValueError("spk_enc needs speaker ids (n_spks > 1)")
            if se.get("mode") not in ("enc", "fused"):
                raise ValueError(f"spk_enc {se}: mode must be enc or fused")
            if "seed" not in se:  # only MatchaAdapter.build_model adds it; the configs have no seed key
                raise ValueError(
                    "spk_enc needs its init seed, matcha.adapter.spk_init_seed(run seed): build the model with "
                    "MatchaAdapter.build_model"
                )
            emb_dim = int(se["emb_dim"])
            self.register_buffer("spk_ref_table", torch.zeros(n_spks, emb_dim, dtype=torch.float32))
            # Seed the CPU generator only: torch.manual_seed would also (lazily) reseed CUDA, which
            # fork_rng(devices=[]) does not restore, so D0b's post-build CUDA RNG would not be R1-spk's.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(se["seed"])
                self.spk_proj = torch.nn.Linear(emb_dim, spk_emb_dim)
            self.spk_res = torch.nn.Parameter(torch.zeros(n_spks, spk_emb_dim)) if se["mode"] == "fused" else None
            self.spk_mode = se["mode"]

    def _speaker_vector(self, spks, spk_ref=None):
        """SPK: ``spks`` (B,) speaker rows -> (B, spk_emb_dim) fp32: ``P(ê)`` (+ ``R[id]`` under C), ê = ``spk_ref``
        (B, emb_dim) when given (base training: the x_ref embeddings), else the speaker's table row (validation,
        adaptation, synthesis). fp32 with autocast off, as R1-spk's embedding lookup gives fp32."""
        spks = spks.long()
        with torch.autocast(device_type=spks.device.type, enabled=False):
            ref = self.spk_ref_table[spks] if spk_ref is None else spk_ref.float()
            out = self.spk_proj(ref)
            if self.spk_res is not None:
                out = out + self.spk_res[spks]
        return out

    def _encode(self, x, x_lengths, spks, stress, word_feats, word_idx):
        """The text encoder, with ``stress`` routed: S5 gives the ids to the duration predictor only; every other arm
        passes them to the encoder as before. Returns (mu_x, logw, x_mask, aux): ``aux`` is None for every arm but D1
        and M1 / M1-abl. D1 gets ``logw`` None and ``aux`` the D1 head's condition (the encoder's detached
        duration-predictor input, with S5's stress embedding under D1+S5), and proj_w is not called. M1 and M1-abl get
        ``aux`` the phone-rate encoder output ``h`` (B, hidden, T_text) that ``forward_smooth`` upsamples."""
        d1 = {} if self.dur_fm is None else {"return_dp_input": True}  # every other arm: the encoder call as before
        if self.dp_stress:
            out = self.encoder(x, x_lengths, spks, None, word_feats, word_idx, dp_stress=stress, **d1)
        else:
            out = self.encoder(x, x_lengths, spks, stress, word_feats, word_idx, **d1)
        if self.dur_fm is not None:
            mu_x, cond, x_mask = out
            return mu_x, None, x_mask, cond
        return out if self.sfm is not None else (*out, None)

    def _smooth(self, h, attn, y_mask):
        """M1: the phone-rate output upsampled by ``attn`` (B, T_text, T_mel), then ``TextEncoder.forward_smooth``
        (upstream matcha_tts.py:229-234, 151-154). Returns (X_g, X_h, t_hat, log_sigma2_hat)."""
        h_y = torch.matmul(attn.squeeze(1).transpose(1, 2), h.transpose(1, 2))
        return self.encoder.forward_smooth(h_y.transpose(1, 2), y_mask)

    def get_losses(self, batch):
        """The losses of ``get_losses_and_stats``: every arm but M1/M1-abl ``BaseLightningClass.get_losses``,
        unchanged; M1/M1-abl their own (THESIS's §10 answer 4 on the M1 brief)."""
        return self.get_losses_and_stats(batch)[0]

    def get_losses_and_stats(self, batch):
        """(losses, stats); the training loss is the sum of the losses, all weight 1, and the stats are only logged.
        Every arm but M1/M1-abl: ``BaseLightningClass.get_losses`` and no stats. M1: ``dur_loss``, ``prior_loss``,
        ``sfm_loss`` (the SFM flow-matching term), ``coarse_loss``, ``mu_loss``, ``t_loss``, ``sigma_loss``, and
        ``BASECFM.compute_loss_sfm``'s ``sfm/*`` batch means; M1-abl: ``dur_loss``, ``prior_loss``, ``diff_loss``
        (R1-spk's CFM loss with mu := X_h), ``coarse_loss``, no stats."""
        if self.sfm is None:
            return super().get_losses(batch), {}
        dur_loss, prior_loss, flow_loss, _, extra = self._forward_batch(batch)
        flow_key = "sfm_loss" if self.sfm == "sfm" else "diff_loss"
        losses = {"dur_loss": dur_loss, "prior_loss": prior_loss, flow_key: flow_loss} | extra["losses"]
        return losses, extra["stats"]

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
        alpha=None,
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
            alpha (float, optional): M1 only, SFM's inference scale (finite, >= 1), required: there is no default
                (THESIS ruling, research/35 §5.2). Refused for every other arm, M1-abl included. M1 also requires
                ``generator``.

        M1 / M1-abl: the decoder starts from the head's X_h (M1: SFM's start state at t~, ``BASECFM.sample_sfm``;
        M1-abl: R1-spk's ``CFM.forward`` with mu := X_h), and ``encoder_outputs`` is the coarse mel X_g. M1 adds
        "sfm": {"t_hat", "sigma2_hat", "t_tilde", "delta": per-item (B,) tensors, "alpha": float}.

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
            # Get speaker embedding (SPK: the encoder path, from the speaker's table row)
            spks = self.spk_emb(spks.long()) if self.spk_mode is None else self._speaker_vector(spks)

        if (dur_generator is None) != (self.dur_fm is None):
            raise ValueError(
                "D1 synthesis needs dur_generator (the duration head's noise)"
                if self.dur_fm is not None
                else "this model has no D1 duration head; got dur_generator"
            )
        if alpha is not None and self.sfm != "sfm":
            raise ValueError("alpha is M1's (SFM) inference scale; this model takes none (M1-abl gets no alpha)")
        if self.sfm == "sfm" and generator is None:
            raise ValueError("M1 synthesis draws its noise from generator (item_seed); got none")
        if self.sfm == "sfm" and alpha is None:
            raise ValueError("M1 synthesis needs an explicit alpha (SFM's inference scale, >= 1); there is no default")

        # Get encoder_outputs `mu_x` and log-scaled token durations `logw` (D1: the head's condition `dp_cond`
        # instead; M1: and the phone-rate output `h`)
        mu_x, logw, x_mask, aux = self._encode(x, x_lengths, spks, stress, word_feats, word_idx)
        dp_cond = aux if self.dur_fm is not None else None
        h = aux if self.sfm is not None else None
        if self.dur_fm is not None:  # D1: sampled log-durations, from the head's own generator
            logw = self.dur_fm(dp_cond, x_mask, dur_generator)

        w = torch.exp(logw) * x_mask
        w_ceil = torch.ceil(w) * length_scale
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_max_length = y_lengths.max()
        y_max_length_ = fix_len_compatibility(y_max_length)

        # Using obtained durations `w` construct alignment map `attn`
        y_mask = sequence_mask(y_lengths, y_max_length_).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        attn = generate_path(w_ceil.squeeze(1), attn_mask.squeeze(1)).unsqueeze(1)

        # Generate sample tracing the probability flow
        sfm_info = None
        if self.sfm is None:
            # Align encoded text and get mu_y
            mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2))
            mu_y = mu_y.transpose(1, 2)
            encoder_outputs = mu_y[:, :, :y_max_length]
            decoder_outputs = self.decoder(mu_y, y_mask, n_timesteps, temperature, spks, generator=generator)
        else:  # M1 / M1-abl: the coarse mel is the encoder output; the decoder starts from the head's X_h
            x_g, xp, tp, logsigma_p = self._smooth(h, attn, y_mask)
            encoder_outputs = x_g[:, :, :y_max_length]
            if self.sfm == "sfm":
                a = check_sfm_alpha(alpha)
                decoder_outputs, sfm_info = self.decoder.sample_sfm(
                    xp, tp, logsigma_p, y_mask, n_timesteps, temperature, a, generator, spks=spks
                )
                sfm_info = sfm_info | {"alpha": a}
            else:
                decoder_outputs = self.decoder(xp, y_mask, n_timesteps, temperature, spks, generator=generator)
        decoder_outputs = decoder_outputs[:, :, :y_max_length]

        t = (dt.datetime.now() - t).total_seconds()
        rtf = t * 22050 / (decoder_outputs.shape[-1] * 256)

        out = {
            "encoder_outputs": encoder_outputs,
            "decoder_outputs": decoder_outputs,
            "attn": attn[:, :, :y_max_length],
            "mel": denormalize(decoder_outputs, self.mel_mean, self.mel_std),
            "mel_lengths": y_lengths,
            "rtf": rtf,
        }
        return out if sfm_info is None else out | {"sfm": sfm_info}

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
        spk_ref=None,
    ):
        """
        Computes 3 losses (M1 / M1-abl: more; see the end of this docstring):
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
            spk_ref (torch.Tensor, optional): SPK only: the (B, emb_dim) normalised embeddings of each item's x_ref
                (base training); None uses the speaker's table row. Refused for every other arm.

        Returns (dur_loss, prior_loss, diff_loss, attn). M1 / M1-abl (``sfm``) return a fifth item, {"losses": ...,
        "stats": ...}: M1's third loss is SFM's flow-matching term and the extra losses are ``coarse_loss``,
        ``mu_loss``, ``t_loss``, ``sigma_loss`` (stats: ``BASECFM.compute_loss_sfm``'s); M1-abl's third is R1-spk's CFM
        loss with mu := X_h and the extra loss is ``coarse_loss`` (no stats). The prior loss is on proj_m's alignment
        mean in every arm.
        """
        if spk_ref is not None and self.spk_mode is None:
            raise ValueError("spk_ref given, but this model has no speaker encoder path (model.spk_enc)")
        if self.n_spks > 1:
            # Get speaker embedding
            spks = self.spk_emb(spks) if self.spk_mode is None else self._speaker_vector(spks, spk_ref)

        # Get encoder_outputs `mu_x` and log-scaled token durations `logw` (D1: the head's condition `dp_cond`
        # instead; M1: and the phone-rate output `h`). Not named `cond`: that is this method's decoder argument.
        mu_x, logw, x_mask, aux = self._encode(x, x_lengths, spks, stress, word_feats, word_idx)
        dp_cond = aux if self.dur_fm is not None else None
        h = aux if self.sfm is not None else None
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
            dur_loss = self.dur_fm.compute_loss(logw_, dp_cond, x_mask)

        # Cut a small segment of mel-spectrogram in order to increase batch size
        #   - "Hack" taken from Grad-TTS, in case of Grad-TTS, we cannot train batch size 32 on a 24GB GPU without it
        #   - Do not need this hack for Matcha-TTS, but it works with it as well
        # Audit C3b: no change; this crop is dead code for the Round arms (configs/model/matcha.yaml out_size: null).
        if self.sfm is not None and out_size is not None:
            raise ValueError("M1 (sfm) trains on full utterances (upstream SFM): out_size must be None")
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

        extra = None
        if self.sfm is None:
            # Compute loss of the decoder
            diff_loss, _ = self.decoder.compute_loss(x1=y, mask=y_mask, mu=mu_y, spks=spks, cond=cond)
        else:  # M1 / M1-abl (upstream matcha_tts.py:229-243): layer 6 at frame rate, the heads, the flow loss
            x_g, xp, tp, logsigma_p = self._smooth(h, attn, y_mask)
            if self.sfm == "sfm":
                sfm_losses, stats = self.decoder.compute_loss_sfm(y, y_mask, xp, tp, logsigma_p, spks=spks, cond=cond)
                diff_loss = sfm_losses.pop("sfm_loss")
            else:  # M1-abl: R1-spk's CFM loss, its draw order and dtype rule, with the head's X_h as the condition
                diff_loss, _ = self.decoder.compute_loss(x1=y, mask=y_mask, mu=xp, spks=spks, cond=cond)
                sfm_losses, stats = {}, {}
            with torch.autocast(device_type=y.device.type, enabled=False):  # fp32 loss sum (brief §3.3)
                coarse_loss = F.mse_loss(x_g.float(), y.float(), reduction="none")
                coarse_loss = torch.sum(coarse_loss) / (torch.sum(y_mask) * self.n_feats)
            extra = {"losses": {"coarse_loss": coarse_loss} | sfm_losses, "stats": stats}

        if self.prior_loss:
            prior_loss = torch.sum(0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask)
            prior_loss = prior_loss / (torch.sum(y_mask) * self.n_feats)
        else:
            prior_loss = 0

        if extra is not None:
            return dur_loss, prior_loss, diff_loss, attn, extra
        return dur_loss, prior_loss, diff_loss, attn
