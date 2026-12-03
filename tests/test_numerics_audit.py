"""Audit C2 and C3a (research/30 section 2): pre-registered gates, CPU, data-free.

CRITERIA (fixed in this file before it was first run; the pre-fix formulas are copied below verbatim as
the reference, so "before" is computed in the same process):

- C2, fp32 islands (``LayerNorm``, ``SnakeBeta``, ``mas_log_prior``), fp32 without autocast: the output
  has the same bit pattern as the pre-fix formula's, and every input and parameter gradient (one fixed
  upstream gradient) is equal (``torch.equal``).
- C2 under fp16 autocast (CPU always; CUDA when visible): the output dtype equals the pre-fix formula's
  (no new downcast), and the island's max |error| against an fp64 golden (the same input values, upcast
  losslessly) is at most the pre-fix formula's. CPU autocast lists differ from CUDA's (e.g. ``pow`` and
  ``rsqrt`` stay fp16 on CPU), so only the CUDA variant speaks for the V100 path.
  Tightened after the first run (2026-12-03), so that removing an island fails a test: strictly below
  for ``LayerNorm`` and ``mas_log_prior``; ``SnakeBeta`` stays "at most" (equal under CUDA promotion).
- C3a, masked flow-matching target: CPU fp32, the round1 model (``num_mid_blocks=1``), one fixed batch of
  two items padded in text and mel, Adam lr 1e-4, every RNG reseeded before each of 3 steps. With the
  pre-fix ``compute_loss`` and with the fixed one: every parameter gradient is equal (``torch.equal``) and
  every parameter after each step has the same bit pattern; ``dur_loss`` and ``prior_loss`` are equal;
  ``diff_loss`` is strictly lower with the fix at every step (only the logged value changes).
"""

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.models.components.flow_matching import BASECFM  # noqa: E402
from matcha.models.components.text_encoder import LayerNorm  # noqa: E402
from matcha.models.components.transformer import SnakeBeta  # noqa: E402
from matcha.models.matcha_tts import mas_log_prior  # noqa: E402

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")),
]


# --- the pre-fix code, verbatim (Ro-Matcha-TTS round1 3b8210d) -----------------------------------------
def old_layernorm(self, x):
    n_dims = len(x.shape)
    mean = torch.mean(x, 1, keepdim=True)
    variance = torch.mean((x - mean) ** 2, 1, keepdim=True)

    x = (x - mean) * torch.rsqrt(variance + self.eps)

    shape = [1, -1] + [1] * (n_dims - 2)
    x = x * self.gamma.view(*shape) + self.beta.view(*shape)
    return x


def old_snakebeta(self, x):
    x = self.proj(x)
    if self.alpha_logscale:
        alpha = torch.exp(self.alpha)
        beta = torch.exp(self.beta)
    else:
        alpha = self.alpha
        beta = self.beta

    x = x + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)

    return x


def old_log_prior(mu_x, y, n_feats):
    const = -0.5 * math.log(2 * math.pi) * n_feats
    factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
    y_square = torch.matmul(factor.transpose(1, 2), y**2)
    y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
    mu_square = torch.sum(factor * (mu_x**2), 1).unsqueeze(-1)
    log_prior = y_square - y_mu_double + mu_square + const
    return log_prior


def old_compute_loss(self, x1, mask, mu, spks=None, cond=None):
    b, _, t = mu.shape

    # random timestep
    t = torch.rand([b, 1, 1], device=mu.device, dtype=mu.dtype)
    # sample noise p(x_0)
    z = torch.randn_like(x1)

    y = (1 - (1 - self.sigma_min) * t) * z + t * x1
    u = x1 - (1 - self.sigma_min) * z

    loss = F.mse_loss(self.estimator(y, mask, mu, t.squeeze(), spks), u, reduction="sum") / (
        torch.sum(mask) * u.shape[1]
    )
    return loss, y


# --- helpers ------------------------------------------------------------------------------------------
def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    ints = {torch.float32: torch.int32, torch.float16: torch.int16, torch.float64: torch.int64}[a.dtype]
    return torch.equal(a.contiguous().view(ints), b.contiguous().view(ints))


def layernorm():
    torch.manual_seed(0)
    m = LayerNorm(8)
    with torch.no_grad():
        m.gamma.copy_(1 + 0.3 * torch.randn(8))
        m.beta.copy_(0.2 * torch.randn(8))
    return m


def snakebeta():
    torch.manual_seed(1)
    m = SnakeBeta(8, 16)
    with torch.no_grad():
        m.alpha.copy_(0.5 * torch.randn(16))  # log scale: alpha = exp(.)
        m.beta.copy_(0.5 * torch.randn(16))
    return m


def mas_inputs(device="cpu"):
    g = torch.Generator().manual_seed(2)
    mu_x = 2.0 * torch.randn(2, 80, 13, generator=g) - 4.0
    y = 2.0 * torch.randn(2, 80, 40, generator=g) - 4.0  # roughly the normalised-mel range
    return mu_x.to(device), y.to(device)


def grads_of(module, inp, out, upstream):
    module.zero_grad(set_to_none=True)
    inp.grad = None
    out.backward(upstream)
    return {"input": inp.grad.clone()} | {n: p.grad.clone() for n, p in module.named_parameters() if p.grad is not None}


# --- C2, fp32: bitwise no-op --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "make, old, shape",
    [(layernorm, old_layernorm, (2, 8, 11)), (snakebeta, old_snakebeta, (2, 11, 8))],
    ids=["layernorm", "snakebeta"],
)
def test_fp32_island_is_bitwise_noop(make, old, shape):
    m = make()
    torch.manual_seed(3)
    x = (3.0 + 2.0 * torch.randn(*shape)).requires_grad_()
    new_out = m(x)
    upstream = torch.randn_like(new_out)
    new_grads = grads_of(m, x, new_out, upstream)
    old_out = old(m, x)
    old_grads = grads_of(m, x, old_out, upstream)
    assert same_bits(new_out.detach(), old_out.detach())
    assert new_grads.keys() == old_grads.keys() and len(new_grads) > 1
    assert all(torch.equal(new_grads[k], old_grads[k]) for k in new_grads)


def test_fp32_mas_log_prior_is_bitwise_noop():
    mu_x, y = mas_inputs()
    assert same_bits(mas_log_prior(mu_x, y, 80), old_log_prior(mu_x, y, 80))


# --- C2, fp16 autocast: same output dtype, no larger error than before ------------------------------
def _max_err(a: torch.Tensor, golden: torch.Tensor) -> float:
    return (a.double() - golden).abs().max().item()


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_layernorm(device):
    m = layernorm().to(device)
    torch.manual_seed(4)
    x16 = (30.0 + 0.5 * torch.randn(2, 8, 11)).half().to(device)  # large mean: cancellation in x - mean
    with torch.autocast(device, dtype=torch.float16):
        new, old = m(x16), old_layernorm(m, x16)
    golden = old_layernorm(copy.deepcopy(m).double(), x16.double())
    assert new.dtype == old.dtype
    assert _max_err(new, golden) < _max_err(old, golden)


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_snakebeta(device):
    m = snakebeta().to(device)
    torch.manual_seed(5)
    x = (2.0 * torch.randn(2, 11, 8)).to(device)
    with torch.autocast(device, dtype=torch.float16):
        new, old = m(x), old_snakebeta(m, x)
    golden = old_snakebeta(copy.deepcopy(m).double(), x.double())
    assert new.dtype == old.dtype
    assert _max_err(new, golden) <= _max_err(old, golden)


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_mas_log_prior(device):
    mu_x, y = mas_inputs(device)  # fp32 in the model too: the encoder's mu is masked by an fp32 mask
    with torch.autocast(device, dtype=torch.float16):
        new, old = mas_log_prior(mu_x, y, 80), old_log_prior(mu_x, y, 80)
    golden = old_log_prior(mu_x.double(), y.double(), 80)
    assert new.dtype == old.dtype == torch.float32
    assert _max_err(new, golden) < _max_err(old, golden)


# --- C3a: masked target, gradient-neutral -------------------------------------------------------------
def _model():
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("train_engine.yaml", overrides=["experiment=round1", "model.decoder.num_mid_blocks=1"])
    torch.manual_seed(6)
    return instantiate(cfg.model)


def _batch():
    g = torch.Generator().manual_seed(7)
    x = torch.randint(1, 178, (2, 9), generator=g)
    x_lengths = torch.tensor([9, 6])
    x[1, 6:] = 0
    y_lengths = torch.tensor([32, 20])
    y = 2.0 * torch.randn(2, 80, 32, generator=g)
    y[1, :, 20:] = 0.0  # as the collate pads
    return x, x_lengths, y, y_lengths


def _train(model, steps=3):
    x, x_lengths, y, y_lengths = _batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    out = []
    for step in range(steps):
        torch.manual_seed(100 + step)
        dur, prior, diff, _ = model(x, x_lengths, y, y_lengths)
        optimizer.zero_grad(set_to_none=True)
        (dur + prior + diff).backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        optimizer.step()
        params = {n: p.detach().clone() for n, p in model.named_parameters()}
        out.append({"dur": dur.detach(), "prior": prior.detach(), "diff": diff.detach(), "grads": grads,
                    "params": params})  # fmt: skip
    return out


def test_masked_target_changes_only_the_logged_loss(monkeypatch):
    base = _model()
    init = copy.deepcopy(base.state_dict())
    new = _train(base)
    ref_model = _model()
    ref_model.load_state_dict(init)
    with monkeypatch.context() as m:
        m.setattr(BASECFM, "compute_loss", old_compute_loss)
        ref = _train(ref_model)
    for i, (r, n) in enumerate(zip(ref, new, strict=True), start=1):
        assert torch.equal(r["dur"], n["dur"]) and torch.equal(r["prior"], n["prior"]), f"step {i}"
        assert n["diff"] < r["diff"], f"step {i}: diff_loss {n['diff']} not below the pre-fix {r['diff']}"
        assert r["grads"].keys() == n["grads"].keys() and len(n["grads"]) > 100, f"step {i}"
        assert [k for k in n["grads"] if not torch.equal(r["grads"][k], n["grads"][k])] == [], f"step {i}: grads"
        assert [k for k in n["params"] if not same_bits(r["params"][k], n["params"][k])] == [], f"step {i}: params"
