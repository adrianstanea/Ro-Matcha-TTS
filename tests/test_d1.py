"""D1, the OT-CFM stochastic duration predictor (research/35 §4; docs/collab/contract/D1-brief.md, signed by THESIS
2026-12-06, collab/contract 8ebfb06).

Pre-registered CPU gates. The criteria are the brief's §6, written here before the D1 code was run; the pinned values
were computed as stated next to them. ``round3_d1`` = R1-spk + ``model.duration_predictor`` (the head ``dur_fm``);
``round3_d1_s5`` = S5 + the same. D1b (the bimodal toy) had its dry run in ``scripts/d1b_toy.py`` first; its rule was
signed after it (research/35 §4.1) and is the last gate below.

- **D0, flag off = the base commit.** For round1_spk, round2_s2, round2_s5 and h31_b1, the probe of
  ``tests/_d1_probe.py`` (state_dict keys and tensors, the global RNG state after the build, a fixed-seed train-mode
  forward with all three losses and every gradient, a fixed-``item_seed`` CPU synthesis) equals, as sha256, the values
  the same probe gave at the base Ro-Matcha-TTS ``fa95827`` (``D0_BASE``). The resolved configs of the existing arms
  carry no ``duration_predictor`` key (their config and identity hashes stay pinned in test_s5_unchanged.py and
  test_h31_unchanged.py).
- **D0b, under D1 nothing outside the head moves** (THESIS condition 1a). With D1 on, every non-head ``state_dict``
  entry at init (names, order, dtypes, bytes) and the global RNG state right after the build (CPU, and every CUDA
  device where present) are bitwise R1-spk's at the same seed; the same for D1+S5 against S5. The head's entries are
  exactly the ``dur_fm.`` keys, at the end. Its init depends on the run seed (``d1_init_seed``). Under D1+S5 (THESIS
  ruling B, research/35 §4.2) the head at init is bitwise the D1 head at the same seed, plus
  ``dur_fm.estimator.conv_1_extra`` (filter 256 x stress 64 x kernel 3), all zeros. At step 0 the prior
  loss is R1-spk's bit for bit (the encoder and its dropout draws come before the head's draws).
- **D1a, port exactness.** Our ``FlowMatchingDurationPrediction`` against upstream shivammehta25/Matcha-TTS
  ``stoc_dur`` 4c35836's, loaded from ``matcha/models/components/duration_predictors.py`` of a ``git archive`` of that
  commit and accepted only at its git blob ``a660fae7``: built after the same global seed, the two have the same
  state_dict (PyTorch's stock default inits, the brief's [U] item); with those weights and the same inputs and seeds,
  ``compute_loss`` (train and eval mode), every parameter gradient, the RNG state after it, and the NFE-10 /
  temperature-0.667 samples (upstream given ``n_timesteps=10, temperature=0.667`` explicitly and the global seed; ours a
  ``torch.Generator`` with the same seed) are bitwise equal in fp32, for the R1-spk condition width (256) and a
  wider plain condition (320; before ruling B this was D1+S5's, whose head is now the 256-wide one plus a zero
  ``conv_1_extra``), batch 3 (ragged) and batch 1 (``t.squeeze()`` to 0-d). ``D1A_SHA256`` pins those outputs, so
  the port stays pinned to upstream's bits when the upstream file isn't at hand. The upstream file is found through
  ``D1_UPSTREAM_DP`` (a path) or ``git archive`` in this repository; neither present skips only the live comparison.
- **D1c, determinism and noise isolation.** (i) The same ``item_seed`` gives bitwise-identical sampled log-durations
  and durations twice in one process and in a second process; another duration seed gives other durations, another
  decoder seed the same durations. (ii) With the head's output patched to R1-spk's ``proj_w`` on the same condition,
  the arm's synthesis is bitwise R1-spk's (every output tensor), for D1 vs R1-spk and D1+S5 vs S5; through
  ``MatchaBackend`` on a D1 export built from an R1-spk export (same weights plus a head), the mel is R1-spk's for the
  same item and seed, ``check_backend`` passes on the D1 export, and the head is called with a generator seeded
  ``item_seed(seed, f"{item_id}#d1-dur")``. Under D1 ``proj_w`` is never called: a call raises. (iii) A synthesis call
  (model and backend) leaves the global RNG state unchanged.
- **Config.** round3_d1 is round1_spk except arm, round, run name, tags and the ``duration_predictor`` block (and
  round3_d1_s5 is round2_s5 except the same); the block enters the resolved config and the identity. Refused: the
  block on another arm, a D1 arm without it, ``name`` other than flow_matching, ``n_timesteps`` < 1 or not an int,
  ``temperature`` <= 0, ``sigma_min`` outside (0, 1), an even ``kernel_size``, an odd ``filter_channels`` or one
  below 4, ``p_dropout`` 1, a ``seed`` key, word features with D1. ``d1_init_seed`` is
  sha256("ro-tts/d1/dur_fm/<seed>")'s first 8 bytes, big-endian, >> 1.
- **Training path (THESIS rulings, research/35 §4.1 no in-loss detach, §4.2 ruling B).** Under D1 ``dur_loss`` is
  the head's CFM loss; on a D1 step it reaches every ``dur_fm.`` parameter and nothing outside the head (no
  ``proj_w``, encoder, speaker-embedding or decoder parameter). On a D1+S5 step at init it reaches every head
  parameter, ``conv_1_extra`` included (non-zero), and nothing else: S5's stress embedding gets exactly 0, because
  ``conv_1_extra`` is zero. With ``conv_1_extra`` set to a fixed non-zero value, the stress embedding gets a non-zero
  gradient from ``dur_loss``, and still no encoder, speaker-embedding or decoder parameter does. The prior and
  flow-matching losses never reach the head.
- **D1b, the bimodal toy (THESIS final rule, research/35 §4.1, set after the declared dry run; ``scripts/d1b_toy.py``,
  budget unchanged: 4,000 steps, 4,096 samples, NFE 10, temperature 0.667).** For every seed 1-3: (a') the mass within
  ±0.35 of log sqrt(27) is <= 0.239 (halfway between a perfect two-mode fit, .006, and the moment-matched single
  Gaussian, .472); (b') each mode's share of the mass in the two ±0.35 mode windows is in [0.25, 0.75]; (c) the
  deterministic predictor is within ±0.05 of log sqrt(27). Marked slow (about 6 CPU minutes).
- **Engine path (added after the first gate run).** round3_d1 trains 2 tiny CPU fp32 steps through
  ``matcha.train_engine``; the export records the block and carries the head, the head moved from its init and
  ``proj_w`` did not, the logged ``dur_loss`` is finite, and ``check_backend`` passes on the export.
- **Precision (kernel-numerics-verifier, the CPU part).** The head's loss, gradients and samples are bitwise the same
  with and without autocast around the forwards (CPU bfloat16 here; the backward outside it, as the engine runs it;
  the V100 fp16 check is a P-gate), and in float32.

    python tests/test_d1.py d1a [<upstream duration_predictors.py>]   # D1a against upstream; prints D1A_SHA256
    python tests/test_d1.py d1c                                        # the D1c(i) digest (the second process)
    python tests/test_d1.py numerics                                   # fp32 head vs an fp64 golden (diagnostic)
"""

import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra.errors import InstantiationException
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _d1_probe import LABELS, batch_for, fingerprint, probe  # noqa: E402
from _d1_probe import build as build_arm  # noqa: E402
from _d1_probe import cfg as arm_cfg  # noqa: E402
from ro_tts_infer.backend import item_seed  # noqa: E402

from matcha.adapter import d1_init_seed, dp_stress_seed  # noqa: E402
from matcha.models.components.duration_predictors import (  # noqa: E402
    FlowMatchingDurationPrediction,
    build_duration_fm,
)
from matcha.models.components.text_encoder import LayerNorm  # noqa: E402

VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")

# --- D0 ------------------------------------------------------------------------------------------------------------
# tests/_d1_probe.py run at the base Ro-Matcha-TTS fa95827 (git archive + that file, sha256 6257ec6f...), umbrella
# 4bbc64d packages, bogdan/ro-tts-matcha:latest (sha256:ee1707dac48a) on staria, CPU, GPUs masked, 2026-12-06
# (log /home/staria/bogdan/verify/d1-logs/d0-base-probe.log). round1_spk state equals test_s5_unchanged.py's pin.
D0_BASE = {
    "round1_spk": {
        "state": "521ef5c3aa5937aa2b9e75f54cc64cb53840977275d0895362bf87565efedcd8",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "748601362c3001bcc05aa888ce77b57ff1a8583d62a995f8637180530db82a4c",
        "synth": "57d1b4a565c6ce7090fdcf82a7491c0d54c6f026cd36817f58601142f938f9b3",
    },
    "round2_s2": {
        "state": "d1d0078be191f54c8a90d586eba68f15ab6254fe08454da4c4163fd274e3c56e",
        "rng": "7dcf43b1eb33a5accb63a40733c0434e0579cdee4551931518cbbaaa0af5fa87",
        "step0": "946193bdc73e830e471df7b40e0472b4ddc63282cd70927ebc7914619d3fd1fe",
        "synth": "f2bbdc43457708d2939a311faf603e1dc5418efccb6d854179036ae97d31879f",
    },
    "round2_s5": {
        "state": "2033f82abfe5d737ee426cee5d92d1519ebbde21de0d90443d132c15de94383d",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "d8745ad8d2fb9d01beada52750b2a0bd8b56f788fb57e7a4ad6fb7a621de4ad2",
        "synth": "57d1b4a565c6ce7090fdcf82a7491c0d54c6f026cd36817f58601142f938f9b3",
    },
    "h31_b1": {
        "state": "d4a8ccc54657e6fb1299df301c12e9012f96fecdcc24c926e569f8c3fcbdb0b5",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "569b00b1fbe89d160787f9f223713879bedd39fb47bab3bb34a784dad0df9d02",
        "synth": "57d1b4a565c6ce7090fdcf82a7491c0d54c6f026cd36817f58601142f938f9b3",
    },
}

# --- D1a -----------------------------------------------------------------------------------------------------------
UPSTREAM_COMMIT = "4c35836fa5aa70ab86b43fb9f9b60f9b30c423bf"
UPSTREAM_PATH = "matcha/models/components/duration_predictors.py"
UPSTREAM_BLOB = "a660fae777a680a61e7d5474f2f6478c7ad79e9b"  # git rev-parse 4c35836:matcha/models/components/...
D1A_PARAMS = {"filter_channels": 256, "kernel_size": 3, "p_dropout": 0.1, "sigma_min": 1e-4}
D1A_PINNED = {"n_timesteps": 10, "temperature": 0.667}
D1A_CASES = ((256, 3), (256, 1), (320, 3), (320, 1))  # (condition width, batch): R1-spk's x_dp, a wider one
D1A_INIT_SEED = 20261206
D1A_SEEDS = (11, 12)
# computed by `python tests/test_d1.py d1a <upstream file>` (bitwise equality to upstream asserted first, every case)
# in bogdan/ro-tts-matcha:latest (sha256:ee1707dac48a) on staria, CPU, 2026-12-06 (log d1-logs/it1.log)
D1A_SHA256 = {
    (256, 3): "a92383c42b012315d5f1cfc3c5a3319e225a310f6e10bda4b0e739f295c1c193",
    (256, 1): "0b1abde92b20700fc16d4078d11b01286378426d47cd156968bf73a66d27d987",
    (320, 3): "e8442930d7d67b628516f84ce806a746d859bb956da0de2de752c25a8ced7021",
    (320, 1): "4cf9d85d9736c048acd3a593b4f337c348860c68b59ca7fa7823b7379eefa7af",
}

D1_ARMS = (("round3_d1", "round1_spk"), ("round3_d1_s5", "round2_s5"))
STRESS_EMB = "encoder.dp_stress_emb.weight"
S5_EXTRA = {"round3_d1_s5": [LABELS], "round2_s5": []}  # the probe adds LABELS for round2_s5 itself
SAMPLING_SEED = 7
WORD_DATA = (
    "+data.word_features={source: ro_bert_cased, revision: 37fb0ffb4bc4f7c4cde429626775685fb18f234f, "
    "do_lower_case: false, strip_accents: false, layers: [9, 10, 11, 12], pool: mean_nonpunct, context: sentence, "
    f"zscore_stats: '{'a' * 64}', cache_key: '{'b' * 64}', train_shard: '/tmp/none.safetensors', "
    "valid_shard: '/tmp/none.safetensors'}"
)


def _sha_tensors(named: dict) -> str:
    return fingerprint(sorted(named.items()))


# === D0 ============================================================================================================


@pytest.mark.parametrize("arm", list(D0_BASE))
def test_d0_flag_off_is_the_base_commit(arm):
    assert probe(arm) == D0_BASE[arm]


@pytest.mark.parametrize("arm", list(D0_BASE))
def test_d0_existing_arms_have_no_duration_predictor(arm):
    c, model, _ = build_arm(arm)
    assert "duration_predictor" not in c.model_dump(mode="json", by_alias=True)["model"]
    assert c.model.duration_predictor is None and model.dur_fm is None
    assert not any(k.startswith("dur_fm.") for k in model.state_dict())
    assert not model.encoder.proj_w._forward_pre_hooks  # proj_w is live off D1


# === D0b ===========================================================================================================


def _cuda_rng():
    return [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []


@pytest.mark.parametrize(("d1_arm", "base_arm"), D1_ARMS)
def test_d0b_nothing_outside_the_head_moves(d1_arm, base_arm):
    _, d1, rng_d1 = build_arm(d1_arm, *S5_EXTRA.get(d1_arm, []))
    cuda_d1 = _cuda_rng()
    _, base, rng_base = build_arm(base_arm)
    cuda_base = _cuda_rng()
    a, b = d1.state_dict(), base.state_dict()
    head = [k for k in a if k.startswith("dur_fm.")]
    assert head and list(a)[-len(head) :] == head  # the head is built last
    assert [k for k in a if not k.startswith("dur_fm.")] == list(b)
    for k, v in b.items():
        assert a[k].dtype == v.dtype and torch.equal(a[k], v), k
    assert torch.equal(rng_d1, rng_base)
    assert len(cuda_d1) == len(cuda_base) and all(torch.equal(x, y) for x, y in zip(cuda_d1, cuda_base, strict=True))


def test_d0b_head_init_follows_the_derived_seed():
    head = {k: v for k, v in build_arm("round3_d1")[1].state_dict().items() if k.startswith("dur_fm.")}
    other = {k: v for k, v in build_arm("round3_d1", "seed=2")[1].state_dict().items() if k.startswith("dur_fm.")}
    assert head.keys() == other.keys()
    assert not torch.equal(head["dur_fm.estimator.conv_1.weight"], other["dur_fm.estimator.conv_1.weight"])
    # stock defaults from the derived seed: the same module built after seeding the global generator directly
    torch.manual_seed(d1_init_seed(1))
    plain = FlowMatchingDurationPrediction(in_channels=256, n_timesteps=10, temperature=0.667, **D1A_PARAMS)
    for k, v in plain.state_dict().items():
        assert torch.equal(head[f"dur_fm.{k}"], v), k


def test_d0b_d1_s5_head_is_the_d1_head_at_init():
    """THESIS ruling B (research/35 §4.2): at the same seed the D1+S5 head is bitwise the D1 head, plus a zero
    ``conv_1_extra``; S5's own parameters are bitwise S5's (test_d0b_nothing_outside_the_head_moves)."""
    d1 = {k: v for k, v in build_arm("round3_d1")[1].state_dict().items() if k.startswith("dur_fm.")}
    s5 = {k: v for k, v in build_arm("round3_d1_s5", *S5_EXTRA["round3_d1_s5"])[1].state_dict().items()
          if k.startswith("dur_fm.")}  # fmt: skip
    assert set(s5) - set(d1) == {"dur_fm.estimator.conv_1_extra"} and set(d1) <= set(s5)
    for k, v in d1.items():
        assert s5[k].dtype == v.dtype and torch.equal(s5[k], v), k
    extra = s5["dur_fm.estimator.conv_1_extra"]
    assert extra.shape == (256, 64, 3) and extra.dtype == torch.float32 and not extra.any()


@pytest.mark.parametrize(("d1_arm", "base_arm"), D1_ARMS)
def test_d0b_step0_prior_loss_is_the_base_arms(d1_arm, base_arm):
    losses = {}
    for arm, extra in ((d1_arm, S5_EXTRA.get(d1_arm, [])), (base_arm, [])):
        _, model, _ = build_arm(arm, *extra)
        model.train()
        torch.manual_seed(5)
        b = batch_for("round2_s5" if "s5" in arm else "round1_spk")
        losses[arm] = model(**b)[:3]
    assert torch.equal(losses[d1_arm][1], losses[base_arm][1])  # prior loss
    assert torch.isfinite(losses[d1_arm][0]) and not torch.equal(losses[d1_arm][0], losses[base_arm][0])


# === D1a ===========================================================================================================


def git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def upstream_file(tmp: Path) -> Path | None:
    """The upstream file: ``D1_UPSTREAM_DP`` if set, else ``git archive`` of the pinned commit here; None if neither."""
    if os.environ.get("D1_UPSTREAM_DP"):
        return Path(os.environ["D1_UPSTREAM_DP"])
    tar = tmp / "upstream.tar"
    res = subprocess.run(
        ["git", "-C", str(ROOT), "archive", "-o", str(tar), UPSTREAM_COMMIT, UPSTREAM_PATH], capture_output=True
    )
    if res.returncode != 0:
        return None
    subprocess.run(["tar", "-xf", str(tar), "-C", str(tmp)], check=True)
    return tmp / UPSTREAM_PATH


def load_upstream(path: Path):
    """The upstream module, accepted only at its git blob. It imports ``SinusoidalPosEmb``/``TimestepEmbedding`` and
    ``LayerNorm`` from this fork's ``matcha`` (decoder.py differs from 4c35836's by a comment; LayerNorm's fp32 island
    computes the same ops in fp32), so the comparison isolates the ported classes."""
    blob = git_blob_sha(path)
    if blob != UPSTREAM_BLOB:
        raise ValueError(f"{path}: git blob {blob} != {UPSTREAM_BLOB} ({UPSTREAM_PATH} at {UPSTREAM_COMMIT})")
    spec = importlib.util.spec_from_file_location("d1_upstream_duration_predictors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ours(width: int):
    return build_duration_fm(D1A_INIT_SEED, in_channels=width, **D1A_PARAMS, **D1A_PINNED)


def theirs(upstream, width: int):
    params = SimpleNamespace(n_channels=width, n_spks=1, spk_emb_dim=0, n_steps=10, **D1A_PARAMS)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(D1A_INIT_SEED)
        return upstream.FlowMatchingDurationPrediction(params)


def d1a_inputs(width: int, batch: int):
    """cond: a masked condition (as ``x_dp`` is); x1: masked MAS-like log-durations log(1e-8 + n), n in 1..11."""
    g = torch.Generator().manual_seed(31)
    lengths = torch.tensor([11, 7, 9][:batch] if batch == 3 else [6])
    t_max = int(lengths.max())
    mask = (torch.arange(t_max)[None, :] < lengths[:, None]).float().unsqueeze(1)
    cond = torch.randn(batch, width, t_max, generator=g) * mask
    frames = torch.randint(1, 12, (batch, 1, t_max), generator=g).float()
    x1 = torch.log(1e-8 + frames) * mask
    return x1, cond, mask


def sample_ours(head, cond, mask, seed):
    return head(cond, mask, torch.Generator().manual_seed(seed))


def sample_theirs(head, cond, mask, seed):
    torch.manual_seed(seed)
    return head(cond, mask, n_timesteps=D1A_PINNED["n_timesteps"], temperature=D1A_PINNED["temperature"])


def d1a_outputs(head, sample, width: int, batch: int, forward_ctx=contextlib.nullcontext) -> dict:
    """Losses, the RNG state after each, every gradient, and samples. ``forward_ctx`` wraps the forwards only; the
    backward runs outside it, as the engine runs it (``with acc.autocast(): loss`` then ``acc.backward(loss)``)."""
    x1, cond, mask = d1a_inputs(width, batch)
    out = {}
    for mode in ("train", "eval"):
        head.train(mode == "train")
        for s in D1A_SEEDS:
            head.zero_grad(set_to_none=True)
            torch.manual_seed(s)
            with forward_ctx():
                loss = head.compute_loss(x1, cond, mask)
            loss.backward()
            out[f"{mode}/{s}/loss"] = loss.detach()
            out[f"{mode}/{s}/rng"] = torch.get_rng_state()
            out |= {f"{mode}/{s}/grad/{n}": p.grad.clone() for n, p in head.named_parameters()}
    head.eval()
    for s in D1A_SEEDS:
        with forward_ctx():
            out[f"sample/{s}"] = sample(head, cond, mask, s).clone()
    return out


def d1a_compare(upstream, width: int, batch: int) -> str:
    """Assert bitwise equality to upstream for one case; return the digest of our outputs."""
    a, b = ours(width), theirs(upstream, width)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), f"init {k}"  # stock default inits from the same seed
    b.load_state_dict(sa, strict=True)
    oa = d1a_outputs(a, sample_ours, width, batch)
    ob = d1a_outputs(b, sample_theirs, width, batch)
    assert oa.keys() == ob.keys()
    for k in oa:
        assert oa[k].dtype == ob[k].dtype and torch.equal(oa[k], ob[k]), f"width {width} batch {batch}: {k}"
    assert all(v.dtype == torch.float32 for k, v in oa.items() if not k.endswith("/rng"))
    return _sha_tensors(oa)


@pytest.fixture(scope="module")
def upstream(tmp_path_factory):
    path = upstream_file(tmp_path_factory.mktemp("upstream"))
    if path is None:
        pytest.skip(f"upstream {UPSTREAM_COMMIT} not available (set D1_UPSTREAM_DP or fetch upstream stoc_dur)")
    return load_upstream(path)


@pytest.mark.parametrize(("width", "batch"), D1A_CASES)
def test_d1a_port_is_upstream_bit_for_bit(upstream, width, batch):
    assert d1a_compare(upstream, width, batch) == D1A_SHA256[width, batch]


@pytest.mark.parametrize(("width", "batch"), D1A_CASES)
def test_d1a_port_outputs_pinned(width, batch):
    assert _sha_tensors(d1a_outputs(ours(width), sample_ours, width, batch)) == D1A_SHA256[width, batch]


def test_d1a_upstream_blob_is_checked(tmp_path):
    fake = tmp_path / "duration_predictors.py"
    fake.write_text("# not upstream\n")
    with pytest.raises(ValueError, match="git blob"):
        load_upstream(fake)


def test_d1a_sampling_draws_nothing_from_the_global_rng():
    head = ours(256).eval()
    _, cond, mask = d1a_inputs(256, 3)
    torch.manual_seed(3)
    before = torch.get_rng_state()
    a, b = sample_ours(head, cond, mask, 5), sample_ours(head, cond, mask, 5)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(a, b) and not torch.equal(a, sample_ours(head, cond, mask, 6))
    with pytest.raises(TypeError, match=r"torch\.Generator"):
        head(cond, mask, None)


# === D1c ===========================================================================================================


def _synth(model, b, *, seed_item="d1c-item", dur_item=None, record=None):
    """Synthesise the batch with the decoder generator of ``seed_item`` and the duration generator of ``dur_item``
    (default: the backend's salted id); ``record`` collects the head's sampled log-durations."""
    hook = None
    if record is not None and model.dur_fm is not None:
        hook = model.dur_fm.register_forward_hook(lambda m, args, out: record.append(out.clone()))
    extra = {k: b[k] for k in ("stress",) if k in b}
    dur_generator = None
    if model.dur_fm is not None:
        dur_generator = torch.Generator().manual_seed(item_seed(SAMPLING_SEED, dur_item or f"{seed_item}#d1-dur"))
    try:
        out = model.synthesise(
            b["x"], b["x_lengths"], n_timesteps=3, temperature=0.667, spks=b["spks"],
            generator=torch.Generator().manual_seed(item_seed(SAMPLING_SEED, seed_item)), dur_generator=dur_generator,
            **extra,
        )  # fmt: skip
    finally:
        if hook is not None:
            hook.remove()
    return {k: v for k, v in out.items() if k != "rtf"}


def d1c_digest() -> str:
    """The D1 model at seed 1: the sampled log-durations and the integer durations of one fixed synthesis."""
    _, model, _ = build_arm("round3_d1")
    model.eval()
    logw = []
    out = _synth(model, batch_for("round1_spk"), record=logw)
    assert len(logw) == 1
    return _sha_tensors({"logw": logw[0], "durations": out["attn"].sum(-1)})


def test_d1c_same_item_seed_same_durations_in_and_across_processes():
    first, second = d1c_digest(), d1c_digest()
    assert first == second
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    res = subprocess.run(
        [sys.executable, str(Path(__file__)), "d1c"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip().splitlines()[-1] == first


def test_d1c_duration_noise_is_its_own_stream():
    _, model, _ = build_arm("round3_d1")
    model.eval()
    b = batch_for("round1_spk")
    base, other_dur, other_dec = [], [], []
    a = _synth(model, b, record=base)
    _synth(model, b, dur_item="another#d1-dur", record=other_dur)
    c = _synth(model, b, seed_item="another-decoder-item", dur_item="d1c-item#d1-dur", record=other_dec)
    assert not torch.equal(base[0], other_dur[0])  # another duration seed: other durations
    assert torch.equal(base[0], other_dec[0])  # another decoder seed: the same durations ...
    assert torch.equal(a["attn"], c["attn"]) and not torch.equal(a["decoder_outputs"], c["decoder_outputs"])


@pytest.mark.parametrize(("d1_arm", "base_arm"), D1_ARMS)
def test_d1c_patched_head_gives_the_base_arms_synthesis(d1_arm, base_arm):
    _, d1, _ = build_arm(d1_arm, *S5_EXTRA.get(d1_arm, []))
    _, base, _ = build_arm(base_arm)
    d1.eval(), base.eval()
    width = base.encoder.proj_w.in_channels
    calls = []

    def base_durations(cond, mask, generator):  # R1-spk's (S5's) proj_w on the same condition
        calls.append(generator.get_state().clone())
        extra = cond[:, width:] if cond.shape[1] > width else None
        return base.encoder.proj_w(cond[:, :width], mask, extra)

    d1.dur_fm.forward = base_durations
    b = batch_for("round2_s5" if "s5" in d1_arm else "round1_spk")
    torch.manual_seed(77)
    before = torch.get_rng_state()
    got = _synth(d1, b)
    assert torch.equal(before, torch.get_rng_state())  # (iii)
    want = _synth(base, b)
    assert got.keys() == want.keys()
    for k in got:
        assert torch.equal(got[k], want[k]), k
    expected = torch.Generator().manual_seed(item_seed(SAMPLING_SEED, "d1c-item#d1-dur")).get_state()
    assert len(calls) == 1 and torch.equal(calls[0], expected)


def test_d1c_proj_w_is_never_called_under_d1():
    _, d1, _ = build_arm("round3_d1")
    b = batch_for("round1_spk")
    with pytest.raises(RuntimeError, match="proj_w must not be called"):
        d1.encoder.proj_w(torch.zeros(1, 256, 4), torch.ones(1, 1, 4))
    d1.train()
    torch.manual_seed(5)
    d1(**b)  # training would raise had proj_w been called
    d1.eval()
    _synth(d1, b)  # and so would synthesis (after training: the encoder's RoPE cache is built outside inference mode)


def test_d1c_synthesis_leaves_the_global_rng_alone():
    for arm, extra in (("round3_d1", []), ("round3_d1_s5", [LABELS])):
        _, model, _ = build_arm(arm, *extra)
        model.eval()
        torch.manual_seed(1234)
        before = torch.get_rng_state()
        _synth(model, batch_for("round2_s5" if "s5" in arm else "round1_spk"))
        assert torch.equal(before, torch.get_rng_state()), arm


def test_d1c_synthesis_refusals():
    _, d1, _ = build_arm("round3_d1")
    _, spk, _ = build_arm("round1_spk")
    b = batch_for("round1_spk")
    d1.eval(), spk.eval()
    args = (b["x"], b["x_lengths"], 3, 0.667, b["spks"])
    with pytest.raises(ValueError, match="needs dur_generator"):
        d1.synthesise(*args, generator=torch.Generator().manual_seed(1))
    with pytest.raises(ValueError, match="no D1 duration head"):
        spk.synthesise(*args, generator=torch.Generator().manual_seed(1), dur_generator=torch.Generator())
    _, d1s5, _ = build_arm("round3_d1_s5", LABELS)
    d1s5.eval()
    with pytest.raises(ValueError, match="needs per-token stress ids"):  # A7 trap (b): no stress, no synthesis
        d1s5.synthesise(*args, generator=torch.Generator(), dur_generator=torch.Generator())
    head = d1s5.dur_fm
    with pytest.raises(ValueError, match="condition"):  # the head itself refuses a condition without stress
        head(torch.zeros(1, 256, 4), torch.ones(1, 1, 4), torch.Generator())


# --- D1c(ii) through the backend: a D1 export built from an R1-spk export -------------------------------------------


def d1_export_from(r1_path: Path, dst: Path) -> Path:
    """The R1-spk export with the D1 config and the D1 head's init weights added: every other weight is R1-spk's."""
    from ro_tts_infer.export import read_export

    from matcha.adapter import MatchaAdapter
    from matcha.engine_config import MatchaRunConfig

    raw = torch.load(r1_path, weights_only=True)
    cfgd = copy.deepcopy(raw["config"])
    cfgd |= {"arm": "round3_d1", "round": "round3", "run_name": "round3-d1", "tags": ["swara1", "round3", "d1", "spk"]}
    p_dropout = cfgd["model"]["encoder"]["encoder_params"]["p_dropout"]
    cfgd["model"]["duration_predictor"] = {
        "name": "flow_matching", "filter_channels": 256, "kernel_size": 3, "p_dropout": p_dropout,
        "sigma_min": 1e-4, "n_timesteps": 10, "temperature": 0.667,
    }  # fmt: skip
    c = MatchaRunConfig.model_validate(cfgd)
    with torch.random.fork_rng(devices=[]):
        model = MatchaAdapter(c, speakers=read_export(r1_path).speaker_map).build_model()
    head = {k: v for k, v in model.state_dict().items() if k.startswith("dur_fm.")}
    assert head and not set(head) & set(raw["model"])
    raw["model"] = raw["model"] | head
    raw["config"] = c.model_dump(mode="json", by_alias=True)
    torch.save(raw, dst)
    return dst


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    from test_backend import make_export

    r1 = make_export(tmp_path_factory.mktemp("r1spk"), "round1_spk")
    return {"r1": r1, "d1": d1_export_from(r1, tmp_path_factory.mktemp("d1") / "d1.pt")}


@needs_manifest
def test_d1c_backend_patched_head_gives_r1spk_mel_and_conformance(exports):
    from ro_tts_infer.contracts import SynthItem
    from ro_tts_infer.testing import check_backend
    from test_backend import SAMPLING

    from matcha.backend import MatchaBackend

    summary = check_backend(MatchaBackend, exports["d1"])
    assert summary["items"] == 3 and summary["speaker"] is not None
    r1, d1 = MatchaBackend(), MatchaBackend()
    r1.load(exports["r1"], device="cpu", dtype="float32")
    d1.load(exports["d1"], device="cpu", dtype="float32")
    assert d1.model.dur_fm is not None and d1.model.dur_fm.n_timesteps == 10 and d1.model.dur_fm.temperature == 0.667
    calls = []

    def r1_durations(cond, mask, generator):
        calls.append(generator.get_state().clone())
        return r1.model.encoder.proj_w(cond, mask)

    d1.model.dur_fm.forward = r1_durations
    code = sorted(r1.export.speaker_ids)[1]
    item = SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker=code)
    torch.manual_seed(4321)
    before = torch.get_rng_state()
    (got,) = d1.synthesise([item], SAMPLING)
    assert torch.equal(before, torch.get_rng_state())  # (iii) through the backend
    (want,) = r1.synthesise([item], SAMPLING)
    assert got.failure is None and got.mel.shape == want.mel.shape and (got.mel == want.mel).all()
    expected = torch.Generator().manual_seed(item_seed(SAMPLING.seed, "rotts-0001#d1-dur")).get_state()
    assert len(calls) == 1 and torch.equal(calls[0], expected)


@needs_manifest
def test_d1_trains_through_the_engine_and_synthesises(tmp_path):
    """round3_d1 end to end on the CPU: 2 engine steps (tiny dims, fp32) write an export whose config records the
    block and whose weights carry the head; the head moved from its init while proj_w (built, unused) did not; the
    logged dur_loss is finite; the backend loads it and check_backend passes."""
    from accelerate.utils import set_seed
    from ro_tts_infer.export import read_export
    from ro_tts_infer.testing import check_backend
    from test_backend import N_SPK, make_export

    from matcha.adapter import MatchaAdapter
    from matcha.backend import MatchaBackend
    from matcha.engine_config import MatchaRunConfig

    path = make_export(tmp_path, "round1_spk", "experiment=round3_d1", f"data.n_spks={N_SPK}")
    raw = torch.load(path, weights_only=True)
    assert raw["config"]["arm"] == "round3_d1" and raw["config"]["model"]["duration_predictor"]["n_timesteps"] == 10
    c = MatchaRunConfig.model_validate(raw["config"])
    with torch.random.fork_rng(devices=[]):
        set_seed(c.seed)  # as the engine builds (effective_init_seed = seed)
        init = MatchaAdapter(c, speakers=read_export(path).speaker_map).build_model().state_dict()
    trained = raw["model"]
    assert set(trained) == set(init)
    assert not torch.equal(trained["dur_fm.estimator.conv_1.weight"], init["dur_fm.estimator.conv_1.weight"])
    for k in (k for k in init if k.startswith("encoder.proj_w.")):
        assert torch.equal(trained[k], init[k]), k  # no gradient: Adam leaves it
    rows = [json.loads(line) for line in (path.parents[1] / "metrics.jsonl").read_text().splitlines() if line]
    dur = [r["dur_loss"] for r in rows if "dur_loss" in r]
    assert len(dur) == 2 and all(math.isfinite(v) for v in dur)
    summary = check_backend(MatchaBackend, path)
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())


# === Config ========================================================================================================


def _dump(c) -> dict:
    return c.model_dump(mode="json", by_alias=True)


@pytest.mark.parametrize(("d1_arm", "base_arm"), D1_ARMS)
def test_config_d1_arm_is_its_base_plus_the_block(d1_arm, base_arm):
    c = arm_cfg(d1_arm, *S5_EXTRA.get(d1_arm, []))
    a, b = _dump(c), _dump(arm_cfg(base_arm))
    block = a["model"].pop("duration_predictor")
    assert block == {
        "name": "flow_matching", "filter_channels": 256, "kernel_size": 3, "p_dropout": 0.1, "sigma_min": 1e-4,
        "n_timesteps": 10, "temperature": 0.667,
    }  # fmt: skip
    differ = {k for k in a if a[k] != b[k]}
    assert differ == {"arm", "round", "run_name", "run_label", "tags", "engine"}
    assert {k for k in a["engine"] if a["engine"][k] != b["engine"][k]} == {
        "run_dir",
        "run_uid",
        "experiment",
        "run_name",
    }
    assert c.identity_config()["model"]["duration_predictor"] == block


def test_d1_init_seed():
    expected = int.from_bytes(hashlib.sha256(b"ro-tts/d1/dur_fm/1").digest()[:8], "big") >> 1
    assert d1_init_seed(1) == expected and 0 <= expected < 2**63
    assert len({d1_init_seed(s) for s in (1, 2, 3)}) == 3 and d1_init_seed(1) != dp_stress_seed(1)


@pytest.mark.parametrize(
    ("arm", "overrides", "match"),
    [
        ("round1_spk", ["+model.duration_predictor={name: flow_matching, filter_channels: 256, kernel_size: 3, "
                        "p_dropout: 0.1, sigma_min: 1.0e-4, n_timesteps: 10, temperature: 0.667}"], "takes no"),
        ("round3_d1", ["~model.duration_predictor"], "needs model.duration_predictor"),
        ("round3_d1", ["model.duration_predictor.name=vits"], "flow_matching"),
        ("round3_d1", ["model.duration_predictor.n_timesteps=0"], "n_timesteps"),
        ("round3_d1", ["model.duration_predictor.n_timesteps=10.0"], "n_timesteps"),
        ("round3_d1", ["model.duration_predictor.temperature=0"], "temperature"),
        ("round3_d1", ["model.duration_predictor.sigma_min=0"], "sigma_min"),
        ("round3_d1", ["model.duration_predictor.sigma_min=1"], "sigma_min"),
        ("round3_d1", ["model.duration_predictor.kernel_size=4"], "odd"),
        ("round3_d1", ["model.duration_predictor.filter_channels=255"], "even"),
        ("round3_d1", ["model.duration_predictor.filter_channels=2"], ">= 4"),
        ("round3_d1", ["model.duration_predictor.p_dropout=1.0"], "p_dropout"),
        ("round3_d1", ["+model.duration_predictor.seed=1"], "seed"),
        ("round3_d1", ["model.word_features.dim=768", WORD_DATA], r"H3\.1 B1, D1"),
    ],
)  # fmt: skip
def test_config_refusals(arm, overrides, match):
    """Each refusal names its field or rule (D1 brief §4)."""
    with pytest.raises(ValidationError, match=match):
        arm_cfg(arm, *overrides)


def test_head_constructor_refusals():
    good = {"in_channels": 8, **D1A_PARAMS, **D1A_PINNED}
    for bad in ({"n_timesteps": 0}, {"n_timesteps": 2.0}, {"temperature": 0.0}, {"sigma_min": 1.0},
                {"kernel_size": 2}, {"filter_channels": 7}, {"filter_channels": 2}, {"p_dropout": 1.0},
                {"in_channels": 0}, {"extra_channels": -1}, {"extra_channels": 2.0}):  # fmt: skip
        with pytest.raises(ValueError):
            FlowMatchingDurationPrediction(**(good | bad))
    # D1+S5 (ruling B): the condition must carry the extra channels, and the estimator refuses a missing extra input
    head = FlowMatchingDurationPrediction(**(good | {"extra_channels": 4}))
    mask = torch.ones(2, 1, 5)
    with pytest.raises(ValueError, match="condition"):
        head.compute_loss(torch.zeros(2, 1, 5), torch.zeros(2, 8, 5), mask)
    with pytest.raises(ValueError, match="extra input channels"):
        head.estimator(torch.zeros(2, 1, 5), mask, torch.zeros(2, 8, 5), torch.zeros(2))
    with pytest.raises(ValueError, match="seed"):
        build_duration_fm(-1, **good)


@pytest.mark.parametrize("arm", ["round3_d1", "round3_d1_s5", "round1_spk"])
def test_d1_refuses_more_than_one_process(arm, monkeypatch):
    """THESIS condition 1c: D1 trains in one process (proj_w gets no gradient, which DDP rejects). A world size above 1
    (torchrun / accelerate launch set WORLD_SIZE) refuses a D1 run in build_engine, before any data is read; every
    other arm passes the check, and a D1 model still builds (inference is not refused)."""
    from matcha.train_engine import build_engine, refuse_multi_process

    monkeypatch.setenv("WORLD_SIZE", "2")
    c = arm_cfg(arm, *S5_EXTRA.get(arm, []))
    if arm == "round1_spk":
        refuse_multi_process(c)
        return
    with pytest.raises(RuntimeError, match="one process"):
        build_engine(c)
    assert build_arm(arm, *S5_EXTRA.get(arm, []))[1].dur_fm is not None
    monkeypatch.setenv("WORLD_SIZE", "1")
    refuse_multi_process(c)


def test_model_without_the_adapters_seed_is_refused():
    """The configs carry no seed key (MatchaAdapter.build_model adds d1_init_seed): building MatchaTTS from the model
    config directly names that, rather than failing with a bare KeyError."""
    import hydra

    model_cfg = arm_cfg("round3_d1").model.model_dump(by_alias=True) | {"n_spks": 16}
    assert "seed" not in model_cfg["duration_predictor"]
    with pytest.raises(InstantiationException, match="d1_init_seed") as refused:
        hydra.utils.instantiate(model_cfg)
    assert isinstance(refused.value.__cause__, ValueError)


# === Training path =================================================================================================


def _grads(model, loss) -> set:
    params = dict(model.named_parameters())
    grads = torch.autograd.grad(loss, list(params.values()), retain_graph=True, allow_unused=True)
    return {n for n, g in zip(params, grads, strict=True) if g is not None and g.any()}


@pytest.mark.parametrize("arm", ["round3_d1", "round3_d1_s5"])
def test_training_gradient_routing(arm):
    _, model, _ = build_arm(arm, *S5_EXTRA.get(arm, []))
    model.train()
    torch.manual_seed(5)
    dur, prior, diff, _ = model(**batch_for("round2_s5" if "s5" in arm else "round1_spk"))
    from_dur, from_prior, from_diff = _grads(model, dur), _grads(model, prior), _grads(model, diff)
    head = {n for n, _ in model.named_parameters() if n.startswith("dur_fm.")}
    # (i) at init: every head parameter and nothing else (no proj_w, encoder, speaker embedding or decoder: x_dp is
    # detached). D1+S5: the head's zero conv_1_extra gets a non-zero gradient and S5's stress embedding exactly 0.
    assert from_dur == head
    assert not any(n.startswith(("decoder.", "spk_emb.", "encoder.")) for n in from_dur)
    assert not (from_prior | from_diff) & head
    if arm != "round3_d1_s5":
        assert "dur_fm.estimator.conv_1_extra" not in head
        return
    params = dict(model.named_parameters())
    assert "dur_fm.estimator.conv_1_extra" in from_dur and not params["dur_fm.estimator.conv_1_extra"].any()
    (g_emb,) = torch.autograd.grad(dur, [params[STRESS_EMB]], retain_graph=True, allow_unused=True)
    assert g_emb is not None and not g_emb.any()  # in the graph (no in-loss detach), zero through the zero weights
    # (ii) conv_1_extra at a fixed non-zero value: the stress embedding gets a non-zero gradient from dur_loss
    # (research/35 §4.1, no in-loss detach), and still nothing else outside the head does
    with torch.no_grad():
        extra = params["dur_fm.estimator.conv_1_extra"]
        extra.copy_(0.01 * torch.randn(extra.shape, generator=torch.Generator().manual_seed(7)))
    torch.manual_seed(5)
    dur2, _, _, _ = model(**batch_for("round2_s5"))
    assert _grads(model, dur2) == head | {STRESS_EMB}


@pytest.mark.slow
def test_d1b_bimodal_toy_rule():
    """D1b (THESIS final rule, research/35 §4.1): every seed passes (a') the dip, (b') the mode balance and (c) the
    deterministic predictor, at the dry run's unchanged budget."""
    spec = importlib.util.spec_from_file_location("d1b_toy", ROOT / "scripts" / "d1b_toy.py")
    toy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(toy)
    assert (toy.STEPS, toy.SEEDS, toy.BATCH * toy.TOKENS, toy.N_SAMPLE_SEQ * toy.TOKENS) == (
        4000,
        (1, 2, 3),
        1024,
        4096,
    )
    assert (toy.HEAD["n_timesteps"], toy.HEAD["temperature"], toy.WINDOW) == (10, 0.667, 0.35)
    rows = [toy.run_seed(s, toy.STEPS) for s in toy.SEEDS]
    for row in rows:
        verdict = toy.d1b_rule(row)
        assert all(verdict.values()), (row, verdict)


# === Precision (kernel-numerics-verifier, CPU part) ================================================================


def test_head_is_fp32_under_autocast():
    head = ours(256)
    x1, cond, mask = d1a_inputs(256, 3)
    plain = d1a_outputs(head, sample_ours, 256, 3)
    cast = d1a_outputs(head, sample_ours, 256, 3, lambda: torch.autocast("cpu", dtype=torch.bfloat16))
    assert plain.keys() == cast.keys()
    for k in plain:
        assert plain[k].dtype == cast[k].dtype and torch.equal(plain[k], cast[k]), k
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert head.compute_loss(x1.bfloat16(), cond.bfloat16(), mask).dtype == torch.float32


# === script modes ==================================================================================================


def _plain_layer_norm(m):
    def forward(x):  # upstream glow-tts LayerNorm, in the input's dtype
        mean = torch.mean(x, 1, keepdim=True)
        variance = torch.mean((x - mean) ** 2, 1, keepdim=True)
        x = (x - mean) * torch.rsqrt(variance + m.eps)
        return x * m.gamma.view(1, -1, 1) + m.beta.view(1, -1, 1)

    return forward


def _numerics() -> dict:
    """fp32 head (reference) vs the same head in fp64 (golden) on the same noise: max |delta logw| and how many
    ceil(exp(logw)) frame counts differ, at the pinned NFE 10 / temperature 0.667. Diagnostic only."""
    rows = {}
    for width, batch in D1A_CASES:
        head = ours(width).eval()
        _, cond, mask = d1a_inputs(width, batch)
        ref = sample_ours(head, cond, mask, 11)
        g64 = copy.deepcopy(head).double()
        for m in g64.modules():  # the golden's LayerNorm in fp64 (the fork's LayerNorm computes in fp32)
            if isinstance(m, LayerNorm):
                m.forward = _plain_layer_norm(m)
        with torch.inference_mode():
            noise = torch.randn((cond.shape[0], 1, cond.shape[2]), generator=torch.Generator().manual_seed(11))
            z = noise.double() * head.temperature
            t_span = torch.linspace(0, 1, head.n_timesteps + 1, dtype=torch.float64)
            gold = g64.solve_euler(z, t_span, cond.double(), mask.double())
        valid = mask.bool()
        err = (ref.double() - gold).abs()[valid].max().item()
        flips = int((torch.ceil(torch.exp(ref.double())) != torch.ceil(torch.exp(gold)))[valid].sum())
        rows[f"{width}x{batch}"] = {"max_abs_logw_err": err, "ceil_flips": flips, "tokens": int(valid.sum())}
    return rows


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "d1c":
        print(d1c_digest())
    elif mode == "d1a":
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(sys.argv[2]) if len(sys.argv) > 2 else upstream_file(Path(tmp))
            if path is None:
                sys.exit("no upstream file: pass its path or fetch upstream stoc_dur")
            up = load_upstream(path)
            print(
                f"upstream {path} blob {UPSTREAM_BLOB} = {UPSTREAM_COMMIT}; torch {torch.__version__}", file=sys.stderr
            )
            for width, batch in D1A_CASES:
                print(f'    ({width}, {batch}): "{d1a_compare(up, width, batch)}",  # bitwise equal to upstream')
    elif mode == "numerics":
        print(json.dumps(_numerics(), indent=1))
    else:
        sys.exit(__doc__)
