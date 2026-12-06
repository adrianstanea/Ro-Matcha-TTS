"""D1: the OT-CFM stochastic duration predictor (research/35 §4; docs/collab/contract/D1-brief.md in the dissertation
repo).

Ported from shivammehta25/Matcha-TTS ``stoc_dur`` at 4c35836fa5aa70ab86b43fb9f9b60f9b30c423bf (2024-03-02, MIT),
``matcha/models/components/duration_predictors.py``: ``DurationPredictorNetworkWithTimeStep`` (lines 42-87, unchanged)
and ``FlowMatchingDurationPrediction`` (lines 111-221). Mehta et al., "Should you use a probabilistic duration model in
TTS? Probably! Especially for spontaneous speech", Interspeech 2024, https://arxiv.org/abs/2406.05401.

The maths is upstream's, op for op (gate D1a: bitwise equal in fp32 to the upstream module): ``sigma_min``, the
training path (``t ~ U(0, 1)`` per utterance and ``z ~ N(0, I)`` from the global RNG, the OT path, the loss
``sum / (sum(mask) * u.shape[1])`` with ``u`` unmasked, ``t.squeeze()``) and the fixed-step Euler solver. Changes:

- **no in-loss detach** (THESIS ruling, research/35 §4.1, collab/thesis 06dc82b; a deviation from upstream line 204,
  ``enc_outputs = enc_outputs.detach()``): the caller detaches what must not train. Under D1 the condition is the
  encoder's already-detached ``x_dp`` (speaker channels included), so nothing changes there; under D1+S5 it also holds
  S5's stress embedding, which therefore trains from the D1 loss as it trains from the duration loss under S5. The
  head's loss, gradients and samples are unchanged (gate D1a);

- the constructor takes plain arguments (``in_channels`` = the condition's channels) instead of upstream's ``params``;
- ``n_timesteps`` and ``temperature`` are the module's own, from the config (pinned 10 / 0.667, the paper's settings),
  not ``forward`` defaults (upstream: 500 / 1, and ``DP.forward`` passes neither);
- inference noise comes from a ``torch.Generator`` the caller passes, drawn on the CPU in float32 and then moved to the
  condition's device, never from the global RNG (the decoder's convention, ``matcha.models.components.flow_matching``);
- the head runs in fp32: autocast is disabled inside it and its inputs are cast to float32 (D1 brief §3.6).
"""

import torch
import torch.nn as nn  # pylint: disable=consider-using-from-import
import torch.nn.functional as F
from einops import pack

from matcha.models.components.decoder import SinusoidalPosEmb, TimestepEmbedding
from matcha.models.components.text_encoder import LayerNorm


class DurationPredictorNetworkWithTimeStep(nn.Module):
    """Similar architecture but with a time embedding support"""

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout):
        super().__init__()
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.p_dropout = p_dropout

        self.time_embeddings = SinusoidalPosEmb(filter_channels)
        self.time_mlp = TimestepEmbedding(
            in_channels=filter_channels,
            time_embed_dim=filter_channels,
            act_fn="silu",
        )

        self.drop = torch.nn.Dropout(p_dropout)
        self.conv_1 = torch.nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = torch.nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = torch.nn.Conv1d(filter_channels, 1, 1)

    def forward(self, x, x_mask, enc_outputs, t):
        t = self.time_embeddings(t)
        t = self.time_mlp(t).unsqueeze(-1)

        x = pack([x, enc_outputs], "b * t")[0]

        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = x + t
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = x + t
        x = self.norm_2(x)
        x = self.drop(x)
        x = self.proj(x * x_mask)
        return x * x_mask


def check_params(in_channels, filter_channels, kernel_size, p_dropout, sigma_min, n_timesteps, temperature):
    """The config validators of ``matcha.engine_config.DurationFMModel``, repeated for direct construction."""
    for name, value in (
        ("in_channels", in_channels),
        ("filter_channels", filter_channels),
        ("kernel_size", kernel_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if kernel_size % 2 != 1:
        raise ValueError(f"kernel_size must be odd (same-length convolution), got {kernel_size}")
    if filter_channels % 2 != 0 or filter_channels < 4:  # SinusoidalPosEmb divides by filter_channels // 2 - 1
        raise ValueError(f"filter_channels must be even and >= 4 (SinusoidalPosEmb), got {filter_channels}")
    if isinstance(n_timesteps, bool) or not isinstance(n_timesteps, int) or n_timesteps < 1:
        raise ValueError(f"n_timesteps must be an int >= 1, got {n_timesteps!r}")
    if not temperature > 0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    if not 0 < sigma_min < 1:
        raise ValueError(f"sigma_min must be in (0, 1), got {sigma_min!r}")
    if not 0 <= p_dropout < 1:
        raise ValueError(f"p_dropout must be in [0, 1), got {p_dropout!r}")


class FlowMatchingDurationPrediction(nn.Module):
    """OT-CFM over per-token log-durations, conditioned on ``in_channels`` channels (D1: the encoder's detached
    duration-predictor input ``x_dp``, speaker channels included, plus S5's stress embedding under D1+S5).

    Shapes: condition ``enc_outputs`` (B, in_channels, T_text), ``mask`` (B, 1, T_text), log-durations (B, 1, T_text).
    """

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, sigma_min, n_timesteps, temperature):
        super().__init__()
        check_params(in_channels, filter_channels, kernel_size, p_dropout, sigma_min, n_timesteps, temperature)
        self.in_channels = in_channels
        self.estimator = DurationPredictorNetworkWithTimeStep(
            1 + in_channels,  # 1 for the durations and in_channels for the condition
            filter_channels,
            kernel_size,
            p_dropout,
        )
        self.sigma_min = sigma_min
        self.n_timesteps = n_timesteps
        self.temperature = temperature

    def _check_condition(self, enc_outputs):
        if enc_outputs.dim() != 3 or enc_outputs.shape[1] != self.in_channels:
            raise ValueError(
                f"the D1 duration head takes a (B, {self.in_channels}, T_text) condition, got "
                f"{tuple(enc_outputs.shape)} (under D1+S5 the stress embedding must be part of it: stress ids are "
                "required)"
            )

    @torch.inference_mode()
    def forward(self, enc_outputs, mask, generator):
        """Sample log-durations (B, 1, T_text) with ``n_timesteps`` fixed Euler steps from
        ``z = randn(B, 1, T_text) * temperature``, the noise drawn from ``generator`` on the CPU in float32."""
        if not isinstance(generator, torch.Generator):
            raise TypeError("the D1 duration head draws its noise from a torch.Generator; got none")
        self._check_condition(enc_outputs)
        with torch.autocast(device_type=enc_outputs.device.type, enabled=False):
            enc_outputs, mask = enc_outputs.float(), mask.float()
            b, _, t = enc_outputs.shape
            noise = torch.randn((b, 1, t), generator=generator, dtype=torch.float32, device="cpu")
            z = noise.to(enc_outputs.device) * self.temperature
            t_span = torch.linspace(0, 1, self.n_timesteps + 1, device=enc_outputs.device)
            return self.solve_euler(z, t_span=t_span, enc_outputs=enc_outputs, mask=mask)

    def solve_euler(self, x, t_span, enc_outputs, mask):
        """Fixed Euler solver, upstream's loop; x (B, 1, T_text), t_span (n_timesteps + 1,)."""
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        sol = []

        for step in range(1, len(t_span)):
            dphi_dt = self.estimator(x, mask, enc_outputs, t)

            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return sol[-1]

    def compute_loss(self, x1, enc_outputs, mask):
        """The conditional flow-matching loss on the target log-durations ``x1`` (B, 1, T_text), in fp32. Draws
        ``t`` (``torch.rand``) and ``z`` (``torch.randn_like``) from the global RNG, as upstream."""
        self._check_condition(enc_outputs)
        with torch.autocast(device_type=enc_outputs.device.type, enabled=False):
            # no enc_outputs.detach() (upstream line 204; THESIS ruling, research/35 §4.1): the caller detaches x_dp,
            # and under D1+S5 the stress embedding in the condition trains from this loss, as under S5
            x1, enc_outputs, mask = x1.float(), enc_outputs.float(), mask.float()
            b, _, t = enc_outputs.shape

            # random timestep
            t = torch.rand([b, 1, 1], device=enc_outputs.device, dtype=enc_outputs.dtype)
            # sample noise p(x_0)
            z = torch.randn_like(x1)

            y = (1 - (1 - self.sigma_min) * t) * z + t * x1
            u = x1 - (1 - self.sigma_min) * z

            loss = F.mse_loss(self.estimator(y, mask, enc_outputs, t.squeeze()), u, reduction="sum") / (
                torch.sum(mask) * u.shape[1]
            )
            return loss


def build_duration_fm(seed, **params):
    """The D1 head with PyTorch's stock default inits drawn from the global CPU generator seeded with ``seed`` (the
    run seed's derivation, ``matcha.adapter.d1_init_seed``), inside ``torch.random.fork_rng``: the global RNG streams
    (CPU and CUDA) are left exactly as they were, so every other module of the model initialises as without the head
    (gate D0b). Only the CPU default generator is seeded (``torch.default_generator``), never ``torch.manual_seed``,
    which would also reseed the CUDA generators that ``fork_rng(devices=[])`` doesn't restore."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"the D1 head's init seed must be a non-negative int, got {seed!r}")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return FlowMatchingDurationPrediction(**params)
