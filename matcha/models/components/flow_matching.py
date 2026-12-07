import math
import numbers
from abc import ABC

import torch
import torch.nn.functional as F

from matcha.models.components.decoder import Decoder
from matcha.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


def check_sfm_alpha(alpha) -> float:
    """SFM's inference scale as a float: finite and >= 1 (arXiv:2505.12226 §3.2.3); NaN, inf, below 1 and bools are
    refused. Any real number is taken, numpy's scalars included (``numbers.Real``; REVIEW collab/review 59d9d41 note
    5). The one check for the model, ``sfm_start`` and ``matcha.backend``."""
    real = isinstance(alpha, numbers.Real) and not isinstance(alpha, bool)
    if not real or not (math.isfinite(alpha) and alpha >= 1):
        raise ValueError(f"SFM needs a finite alpha >= 1 (arXiv:2505.12226 §3.2.3), got {alpha!r}")
    return float(alpha)


class BASECFM(torch.nn.Module, ABC):
    def __init__(
        self,
        n_feats,
        cfm_params,
        n_spks=1,
        spk_emb_dim=128,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.n_spks = n_spks
        self.spk_emb_dim = spk_emb_dim
        self.solver = cfm_params.solver
        if hasattr(cfm_params, "sigma_min"):
            self.sigma_min = cfm_params.sigma_min
        else:
            self.sigma_min = 1e-4

        self.estimator = None

    @torch.inference_mode()
    def forward(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, generator=None):
        """Forward diffusion

        Args:
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            n_timesteps (int): number of diffusion steps
            temperature (float, optional): temperature for scaling noise. Defaults to 1.0.
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            cond: Not used but kept for future purposes
            generator (torch.Generator, optional): inference only (ro_tts_infer backends). When given, the
                noise is drawn from it on the CPU in float32 and then moved to mu's device and dtype, so the
                global RNG is never touched. None (the default) draws ``torch.randn_like`` as before, unchanged.

        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        if generator is None:
            z = torch.randn_like(mu) * temperature
        else:
            noise = torch.randn(mu.shape, generator=generator, dtype=torch.float32, device="cpu")
            z = noise.to(device=mu.device, dtype=mu.dtype) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        return self.solve_euler(z, t_span=t_span, mu=mu, mask=mask, spks=spks, cond=cond)

    def solve_euler(self, x, t_span, mu, mask, spks, cond):
        """
        Fixed euler solver for ODEs.
        Args:
            x (torch.Tensor): random noise
            t_span (torch.Tensor): n_timesteps interpolated
                shape: (n_timesteps + 1,)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            cond: Not used but kept for future purposes
        """
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        # I am storing this because I can later plot it by putting a debugger here and saving it to a file
        # Or in future might add like a return_all_steps flag
        sol = []

        for step in range(1, len(t_span)):
            dphi_dt = self.estimator(x, mask, mu, t, spks, cond)

            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return sol[-1]

    def compute_loss(self, x1, mask, mu, spks=None, cond=None):
        """Computes diffusion loss

        Args:
            x1 (torch.Tensor): Target
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): target mask
                shape: (batch_size, 1, mel_timesteps)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            spks (torch.Tensor, optional): speaker embedding. Defaults to None.
                shape: (batch_size, spk_emb_dim)

        Returns:
            loss: conditional flow matching loss
            y: conditional flow
                shape: (batch_size, n_feats, mel_timesteps)
        """
        b, _, t = mu.shape

        # random timestep
        t = torch.rand([b, 1, 1], device=mu.device, dtype=mu.dtype)
        # sample noise p(x_0)
        z = torch.randn_like(x1)

        y = (1 - (1 - self.sigma_min) * t) * z + t * x1
        u = x1 - (1 - self.sigma_min) * z

        # Audit C3a: the estimator's output is masked (Decoder returns output * mask) but u was not, so padded
        # frames added sum(u**2) there, a parameter-independent term: it inflated the logged loss but not the
        # gradients. Masking u removes it from the loss; gradients and updates are unchanged
        # (tests/test_numerics_audit.py).
        loss = F.mse_loss(self.estimator(y, mask, mu, t.squeeze(), spks), u * mask, reduction="sum") / (
            torch.sum(mask) * u.shape[1]
        )
        return loss, y

    # --- M1: shallow flow matching (SFM) -------------------------------------------------------------------------
    # Ported from ydqmkkx/ShallowFlowMatching-TTS 4b8b06d (no licence: research use only),
    # Matcha-TTS-sfm/matcha/models/components/flow_matching.py (git blob e959e57a), BASECFM.compute_loss (54-101) and
    # forward (35-52); Yang et al., "Shallow Flow Matching for Coarse-to-Fine Text-to-Speech Synthesis",
    # arXiv:2505.12226 v2, §3.2.1-3.2.3 and App. 12. The maths is upstream's op for op (gate M1a). Changed from upstream
    # (docs/collab/contract/M1-brief.md §3.3-§3.4): the estimator keeps this fork's signature and gets zeros in its mu
    # slot (the decoder keeps R1-spk's width, so the SFM estimator is unconditioned in function); the loss is an fp32
    # island; inference noise comes from a caller's generator; the sampler is a hand-written fixed-grid Euler on
    # upstream's grid, per item, instead of ``torchdiffeq.odeint(method="euler")`` with ``t_h.item()``.

    def compute_loss_sfm(self, x1, mask, xp, tp, logsigma_p, spks=None, cond=None):
        """The SFM training losses (upstream ``compute_loss``, flow_matching.py:54-101 at 4b8b06d).

        x1: target mel (B, n_feats, T_mel); mask: (B, 1, T_mel); xp, tp, logsigma_p: the head's X_h (B, n_feats,
        T_mel), t_hat and log sigma2_hat (B, 1, 1) (``TextEncoder.forward_smooth``); spks: (B, spk_emb_dim) or None.

        Returns (losses, stats). losses: ``sfm_loss`` (the flow-matching term), ``mu_loss``, ``t_loss``,
        ``sigma_loss`` (0-d fp32 tensors). stats (detached, batch means, upstream's ``value_dict``): ``sfm/t_hat``
        (tp), ``sfm/t_h`` (th, after the 1/Delta scaling), ``sfm/sigma2_hat`` (exp of log sigma2_hat), ``sfm/sigma2_h``
        (after 1/Delta^2), ``sfm/delta`` and ``sfm/delta_gt_1`` (the share of items with Delta > 1).

        - Draw order as upstream: ``x0 = randn_like(x1)`` first, then ``t = rand([B, 1, 1], dtype=x1.dtype)`` (fp32).
        - X_h is not detached in x_t and u, so the flow-matching loss trains the head and the encoder (upstream 79-81);
          t_h and sigma2_h are computed from the detached X_h.
        - fp32 island (brief §3.3): everything but the estimator call runs with autocast off on ``.float()`` inputs;
          in fp32 the ops are upstream's. The estimator call runs under the caller's autocast.
        """
        with torch.autocast(device_type=x1.device.type, enabled=False):
            x1, mask, xp = x1.float(), mask.float(), xp.float()
            tp, logsigma_p = tp.float(), logsigma_p.float()
            b = x1.shape[0]
            th = torch.sum(xp.detach() * x1, dim=1) / (torch.sum(x1 * x1, dim=1) + 1e-8)  # [b, seq]
            th = torch.sum(th, dim=1) / torch.sum(mask.squeeze(1), dim=1)
            th = th[:, None, None]
            sigma_h = F.mse_loss(xp.detach(), th * x1, reduction="none")
            sigma_h = torch.sum(sigma_h, dim=[1, 2], keepdim=True) / (
                torch.sum(mask, dim=[1, 2], keepdim=True) * x1.shape[1]
            )

            delta = torch.clamp(torch.sqrt(sigma_h) + (1 - self.sigma_min) * th, min=1.0)
            th = th / delta
            sigma_h = sigma_h / delta**2
            xp = xp / delta

            mu_loss = F.mse_loss(xp, th * x1, reduction="none")
            mu_loss = torch.sum(mu_loss) / (torch.sum(mask) * x1.shape[1])

            t_loss = F.mse_loss(tp, th, reduction="mean")
            sigma_loss = F.mse_loss(logsigma_p, torch.log(sigma_h + 1e-8), reduction="mean")

            x0 = torch.randn_like(x1)
            # random timestep
            t = torch.rand([b, 1, 1], device=x1.device, dtype=x1.dtype)
            xp = torch.sqrt(torch.clamp((1 - (1 - self.sigma_min) * th) ** 2 - sigma_h, min=0.0)) * x0 + xp
            xt = (1 - t) * xp + t * (x1 + self.sigma_min * x0)
            ut = (x1 + self.sigma_min * x0 - xp) / (1 - th)

            xt = xt * mask
            ut = ut * mask
            t = (1 - th) * t + th

        # the mu slot carries zeros: the SFM estimator is unconditioned (brief §1, "Decoder mu slot")
        vt = self.estimator(xt, mask, torch.zeros_like(xt), t.squeeze(), spks, cond)
        with torch.autocast(device_type=x1.device.type, enabled=False):
            fm_loss = F.mse_loss(vt.float(), ut, reduction="sum") / (torch.sum(mask) * ut.shape[1])
            stats = {
                "sfm/t_hat": torch.mean(tp),
                "sfm/t_h": torch.mean(th),
                "sfm/sigma2_hat": torch.mean(torch.exp(logsigma_p)),
                "sfm/sigma2_h": torch.mean(sigma_h),
                "sfm/delta": torch.mean(delta),
                "sfm/delta_gt_1": torch.mean((delta > 1).float()),
            }
        losses = {"sfm_loss": fm_loss, "mu_loss": mu_loss, "t_loss": t_loss, "sigma_loss": sigma_loss}
        return losses, {k: v.detach() for k, v in stats.items()}

    def sfm_start(self, xp, tp, logsigma_p, x0, alpha):
        """The SFM start state (upstream ``forward``, flow_matching.py:39-46 at 4b8b06d; paper §3.2.3).

        x0: the noise already scaled by the temperature, xp's shape. Delta = max(alpha (sqrt(sigma2_hat) + (1 -
        sigma_min) t_hat), 1); t_hat, X_h <- alpha x / Delta; sigma2_hat <- alpha^2 sigma2_hat / Delta^2; the start
        X_t~ = sqrt(max((1 - (1 - sigma_min) t~)^2 - sigma2~, 0)) x0 + X_h~. Returns (X_t~, t~, info) with t~ (B, 1, 1)
        and info's per-item (B,) tensors ``t_hat``, ``sigma2_hat``, ``t_tilde``, ``delta`` and ``noise_coef`` (the
        start's noise coefficient)."""
        alpha = check_sfm_alpha(alpha)
        sigma_p = torch.exp(logsigma_p)
        info = {"t_hat": tp.reshape(-1), "sigma2_hat": sigma_p.reshape(-1)}
        delta = torch.clamp(alpha * (torch.sqrt(sigma_p) + (1 - self.sigma_min) * tp), min=1.0)
        tp = alpha * tp / delta
        sigma_p = alpha**2 * sigma_p / delta**2
        xp = alpha * xp / delta
        coef = torch.sqrt(torch.clamp((1 - (1 - self.sigma_min) * tp) ** 2 - sigma_p, min=0.0))
        xp = coef * x0 + xp
        # noise_coef: 0 under the clamp in exact arithmetic, a rounding residue in fp32 (research/35 §5.3 (d))
        info |= {"t_tilde": tp.reshape(-1), "delta": delta.reshape(-1)}
        info["noise_coef"] = coef.reshape(-1)
        return xp, tp, info

    def solve_euler_sfm(self, x, t_start, n_timesteps, mask, spks=None, cond=None):
        """Fixed-grid Euler from each item's t~ to 1 in ``n_timesteps`` steps, on upstream's grid
        ``torch.linspace(t~, 1, n_timesteps + 1)`` (one per item; upstream builds it from ``t_h.item()``, so batch 1),
        evaluating the estimator at the grid points, x <- x + (t_{k+1} - t_k) v(x, t_k), as torchdiffeq's fixed-grid
        ``euler`` does. t_start: (B, 1, 1). The estimator gets zeros in its mu slot and the per-item times (B,)."""
        grid = torch.stack(
            [torch.linspace(t0, 1, n_timesteps + 1, device=x.device) for t0 in t_start.reshape(-1).tolist()]
        )
        mu0 = torch.zeros_like(x)  # the unconditioned estimator (brief §1)
        for k in range(n_timesteps):
            dt = (grid[:, k + 1] - grid[:, k]).reshape(-1, 1, 1)
            x = x + dt * self.estimator(x, mask, mu0, grid[:, k], spks, cond)
        return x

    @torch.inference_mode()
    def sample_sfm(self, xp, tp, logsigma_p, mask, n_timesteps, temperature, alpha, generator, spks=None, cond=None):
        """M1 synthesis: ``sfm_start`` then ``solve_euler_sfm``. The noise ``x0`` is drawn from ``generator`` on the
        CPU in float32 (xp's shape, the ``item_seed`` stream), moved to xp's device and dtype and scaled by
        ``temperature``; the global RNG is never used. Returns (mel (B, n_feats, T_mel), info) with the per-item
        ``t_hat``, ``sigma2_hat``, ``t_tilde``, ``delta``, ``noise_coef`` (B,) of ``sfm_start``."""
        if not isinstance(generator, torch.Generator):
            raise TypeError("M1 synthesis draws its noise from a torch.Generator (item_seed); got none")
        noise = torch.randn(xp.shape, generator=generator, dtype=torch.float32, device="cpu")
        x0 = noise.to(device=xp.device, dtype=xp.dtype) * temperature
        x, t_start, info = self.sfm_start(xp, tp, logsigma_p, x0, alpha)
        return self.solve_euler_sfm(x, t_start, n_timesteps, mask, spks, cond), info


class CFM(BASECFM):
    def __init__(self, in_channels, out_channel, cfm_params, decoder_params, n_spks=1, spk_emb_dim=64):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            n_spks=n_spks,
            spk_emb_dim=spk_emb_dim,
        )

        in_channels = in_channels + (spk_emb_dim if n_spks > 1 else 0)
        # Just change the architecture of the estimator here
        self.estimator = Decoder(in_channels=in_channels, out_channels=out_channel, **decoder_params)
