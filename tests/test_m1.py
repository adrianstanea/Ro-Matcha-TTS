"""M1, shallow flow matching (SFM) for Matcha, and its ablated control M1-abl (research/35 §5;
docs/collab/contract/M1-brief.md, signed by THESIS; its header's §10 answers override the body).

Pre-registered CPU gates: the criteria are the brief's §6, written here before the M1 code was run. Pinned values were
computed as stated next to them. ``round3_m1`` = R1-spk + ``model.sfm`` (mode ``sfm``); ``round3_m1_abl`` = R1-spk +
``model.sfm`` (mode ``abl``). Upstream: ydqmkkx/ShallowFlowMatching-TTS 4b8b06d, ``Matcha-TTS-sfm/matcha/`` (no
licence: research use only, so no upstream file is stored in this repository).

- **D0, flag off = the base commit.** For round1, round1_marks, round1_spk, round2_s2, round2_s5 and h31_b1 (all six
  exist at fa95827), the probe of ``tests/_m1_probe.py`` (state_dict keys and tensors, the global RNG state after the
  build, a fixed-seed train-mode forward with all three losses and every gradient, a fixed-``item_seed`` CPU synthesis)
  equals, as sha256, the values the same probe gave at the base Ro-Matcha-TTS ``fa95827`` (``D0_BASE``). Their resolved
  configs carry no ``sfm`` key and their models no SFM module.
- **D0b.** For M1 and for M1-abl at seed 1: every pre-existing ``state_dict`` entry (names, order, dtypes, bytes) and
  the global RNG state right after the build (CPU; CUDA where present) are bitwise R1-spk's at the same seed; the only
  new entries are ``encoder.proj_mu.*`` and ``encoder.proj_sfm.*`` (82 output rows); M1's and M1-abl's new modules are
  bitwise equal; they are PyTorch's stock inits drawn after seeding the CPU generator with ``m1_init_seed(seed)``, and
  another seed gives other values. The decoder keeps R1-spk's width, so its time embedding is 224 wide (§10 answer 1).
- **M1a (parity with upstream; fp32, CPU).** Upstream's four files, accepted only at their git blobs
  (``UPSTREAM_BLOBS``), from ``M1_UPSTREAM_DIR`` (fetched at test-prep time); torchdiffeq in a throwaway env only.
  A shared stub estimator (``Stub``; both call signatures wrapped), identical weights, inputs and seeds:
  (i) ``compute_loss_sfm``'s four terms, upstream's ``value_dict``, the RNG state after, and the gradients of their sum
  for X_h, t_hat, log sigma2_hat and the stub equal upstream ``BASECFM.compute_loss`` bitwise (batch 3 ragged, one item
  with Delta > 1; batch 1); (ii) ``TextEncoder.forward`` (5 layers) and ``forward_smooth`` (X_g, X_h, t_hat,
  log sigma2_hat), train and eval mode, every output, the RNG state and every gradient equal upstream's; (iii) the
  start state, t~ and the Euler endpoint of ``sfm_start`` + ``solve_euler_sfm`` equal upstream ``forward``
  (``odeint(method="euler")``) for alpha 1 and 2.5, NFE 10, temperature 0.667, batch 1: bitwise, or, if odeint's time
  arithmetic differs, a tolerance THESIS fixes after the declared dry run (``python tests/test_m1.py m1a-dry``);
  (iv, added) the whole model with precomputed durations (upstream ``MatchaTTS.forward``/``synthesise`` against ours):
  the seven losses, the values, every gradient, and the batch-1 synthesis at alpha 1 and 2.5. ``M1A_SHA256`` pins our
  outputs, so the normal suite needs neither upstream code nor torchdiffeq (the G1a pattern). The pins reproduce only in
  the staria container image (bogdan/ro-tts-matcha, NGC torch 2.6.0a0+df5bbc09d1.nv24.12, CPU): on stock torch
  2.6.0+cpu the hashes differ (REVIEW collab/review 59d9d41). They cover fp32 on the CPU only, with batch-1 synthesis
  (``sample/*`` and the model case's synthesis; the loss cases are batch 3 and 1): no fp16 and no batched synthesis
  is pinned (more pins need torchdiffeq, which is not approved).
- **M1a-info (informational; no tolerance yet).** With the mu slot zero, the decoder's output does not depend on the
  slot's input weights: ``python tests/test_m1.py m1a-info`` reports the largest difference after re-randomising them.
- **M1b (analytic).** (i) For X_h = c y + s n (n independent of y, F x T = 80 x 4000): t_h within 0.01 of c and
  sigma2_h within 0.005 of s^2 without the clamp (c 0.4, s 0.3); with it (c 0.9, s 0.3), Delta within 0.01 of
  s + (1 - sigma_min) c and t_h, sigma2_h the scaled values; mu_loss equals sigma2_h (rtol 1e-4). (ii) With the exact
  velocity of a point-mass target y, Euler from X_t~ reaches y + sigma_min z (z the start's noise coordinate) within
  rtol 1e-5 / atol 1e-5, per item with two different t~. (iii) Delta = max(alpha (sqrt(sigma2_hat) + (1 - sigma_min)
  t_hat), 1) bitwise on a grid, Delta > 1 exactly when that value exceeds 1, and then (1 - sigma_min) t~ + sigma~ = 1
  within 1e-6; alpha < 1 is refused.
- **M1c (determinism, both arms).** The same ``item_seed`` gives a bitwise-identical synthesis twice in one process and
  in a second process; x0 is the ``item_seed`` stream (times the temperature); synthesis leaves the global RNG alone;
  M1 synthesis without a generator is refused. Batch 3 against three batch-1 runs: informational
  (``python tests/test_m1.py m1c-batch``).
- **M1-abl parity.** M1-abl's ``diff_loss`` equals R1-spk's ``BASECFM.compute_loss`` called with mu := X_h (the head's
  rows 2.., not X_g) from the same RNG state, bitwise; its synthesis equals ``CFM.forward`` with mu := X_h and the same
  generator, bitwise.
- **Routing.** M1: ``t_loss``, ``sigma_loss`` and ``mu_loss`` reach ``proj_sfm`` and the encoder layers, never the
  decoder or ``proj_mu``; ``coarse_loss`` reaches ``proj_mu`` and never the decoder or ``proj_sfm``; ``sfm_loss``
  reaches the decoder and ``proj_sfm``'s X_h rows (X_h is not detached), not ``proj_mu``; ``dur_loss`` only
  ``proj_w``. The decoder's mu slot carries zeros under M1 (training and synthesis) and X_h under M1-abl. M1-abl: the
  head's t / log sigma2 rows get exactly zero gradient, its X_h rows a non-zero one.
- **Loss keys (§10 answer 4).** M1: dur_loss, prior_loss, sfm_loss, coarse_loss, mu_loss, t_loss, sigma_loss; M1-abl:
  dur_loss, prior_loss, diff_loss, coarse_loss; the training step sums exactly these and also logs, under M1 only, the
  ``sfm/*`` statistics.
- **Engine path.** Each arm trains 2 tiny CPU fp32 steps through ``matcha.train_engine``; the export records the block
  and carries the heads, which moved from their init; the logged keys are exactly the engine's, the arm's losses and
  (M1) the statistics; ``check_backend`` passes; the backend synthesises at NFE 10 (M1 at alpha 1 and 2.5, recording
  t_hat, sigma2_hat, t~, Delta per item); M1-abl refuses an alpha.
  Result (2026-12-06, after the criteria were fixed): M1-abl passed ``check_backend``; **M1 failed it** at "a different
  seed gave the same mel". Diagnosis: the 2-step export predicts sigma2_hat near 1, so Delta > 1 for every item, and
  with Delta clamped the start's noise coefficient sqrt(max((1 - (1 - sigma_min) t~)^2 - sigma2~, 0)) is 0 (upstream's
  maths, M1a), so the mel is seed-independent. Under the clamp alpha cancels too, which the engine test checks
  instead of "alpha 1 and 2.5 differ".
  THESIS ruling (research/35 §5.2, collab/thesis 7fed5a5), replacing the strict xfail of the first pass: (i) an M1
  export whose head is set so that Delta < 1 (no clamp) on every item passes ``check_backend`` in full, seed
  dependence included; (ii) with the head set so that Delta > 1 on every item, the mel is seed-independent and the
  other conformance checks hold. alpha has no default: an M1 export without ``SamplingSpec.alpha`` or ``sfm_alpha``
  is refused at synthesis, and so is M1 ``synthesise`` without alpha. alpha must be finite and >= 1 everywhere.
  ``sfm_metadata`` is keyed (item_id, seed, alpha) and cleared by ``load``. The legacy entry points (CLI, Gradio app,
  ONNX export, Lightning validation plot) refuse an M1 model.
- **Config.** round3_m1 / round3_m1_abl are round1_spk except arm, round, run name, tags and the ``sfm`` block, which
  enters the resolved config and the identity. Refused: the block on another arm, an M1 arm without it, the other
  arm's mode or an unknown one, ``smoothing_layers`` other than 1, ``head_filter_channels`` < 4 or not an int, an even
  ``head_kernel_size``, ``head_p_dropout`` 1, a ``seed`` key, and the block with dp_stress, n_stress > 0, word
  features or an out_size crop. ``m1_init_seed`` is sha256("ro-tts/m1/sfm/<seed>")'s first 8 bytes, big-endian, >> 1.
- **Precision (kernel-numerics-verifier, the CPU part).** Under CPU bfloat16 autocast with bfloat16 inputs, the
  island's losses and statistics are fp32 and bitwise those of the same values in fp32 without autocast (an
  elementwise stub, so only the island is tested); ``forward_smooth``'s t_hat / log sigma2_hat are fp32.
  ``python tests/test_m1.py numerics``: fp32 island (target) and bfloat16 (reference) against an fp64 golden.

    python tests/test_m1.py m1a <upstream dir>       # M1a (i)-(iv) against upstream; prints M1A_SHA256
    python tests/test_m1.py m1a-dry <upstream dir>   # M1a (iii) and (iv) differences, without asserting
    python tests/test_m1.py m1a-info                 # M1a-info numbers
    python tests/test_m1.py m1c <arm>                # the M1c digest (the second process)
    python tests/test_m1.py m1c-batch                # batch 3 vs three batch-1 runs (informational)
    python tests/test_m1.py numerics                 # the fp32 island against fp64 (diagnostic)
    python tests/test_m1.py clamp-seed <empty dir>   # clamped heads: noise coefficient and seed-7/8 mel difference
    python tests/test_m1.py legacy-refusals          # the ONNX export's refusal (a subprocess of the test)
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
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra.errors import InstantiationException
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _m1_probe import LABELS, batch_for, fingerprint, probe, speakers  # noqa: E402
from _m1_probe import build as build_arm  # noqa: E402
from _m1_probe import cfg as arm_cfg  # noqa: E402

from matcha.adapter import dp_stress_seed, m1_init_seed  # noqa: E402
from matcha.models.components.flow_matching import BASECFM, CFM, check_sfm_alpha  # noqa: E402
from matcha.models.components.text_encoder import DurationPredictor, TextEncoder, build_sfm_heads  # noqa: E402
from ro_tts_infer.backend import item_seed  # noqa: E402

VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")

# --- D0 ------------------------------------------------------------------------------------------------------------
# tests/_m1_probe.py run at the base Ro-Matcha-TTS fa95827 (git archive + that file, sha256 89d9c5d3...), umbrella
# 4bbc64d packages, bogdan/ro-tts-matcha:latest (sha256:ee1707dac48a) on staria, CPU, GPUs masked, 2026-12-06
# (log /home/staria/bogdan/verify/m1v1-logs/d0-base-probe.log). round1_spk / round2_s2 / round2_s5 / h31_b1 state, rng
# and step0 equal D1's pins (tests/test_d1.py on contract/d1); synth differs from D1's by the item id only.
D0_BASE = {
    "round1": {
        "state": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "rng": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "step0": "0e7081ab30c78103aa6761b06fc21aaf3df2634b2cd0630b07f97e6c28aae7cd",
        "synth": "5eb76a784978b2386cf9cd354ddb252adb3a998996a30f505e3f6f5dd2e7f6fd",
    },
    "round1_marks": {
        "state": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "rng": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "step0": "0e7081ab30c78103aa6761b06fc21aaf3df2634b2cd0630b07f97e6c28aae7cd",
        "synth": "5eb76a784978b2386cf9cd354ddb252adb3a998996a30f505e3f6f5dd2e7f6fd",
    },
    "round1_spk": {
        "state": "521ef5c3aa5937aa2b9e75f54cc64cb53840977275d0895362bf87565efedcd8",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "748601362c3001bcc05aa888ce77b57ff1a8583d62a995f8637180530db82a4c",
        "synth": "8a09753eae647fc878abd156b9f598b6519d9b49309ad6073400e393cc0e20dd",
    },
    "round2_s2": {
        "state": "d1d0078be191f54c8a90d586eba68f15ab6254fe08454da4c4163fd274e3c56e",
        "rng": "7dcf43b1eb33a5accb63a40733c0434e0579cdee4551931518cbbaaa0af5fa87",
        "step0": "946193bdc73e830e471df7b40e0472b4ddc63282cd70927ebc7914619d3fd1fe",
        "synth": "0119714c89742fec83a5c776ac3d4a2c145ba69fb16dae62dd128d1d17a32410",
    },
    "round2_s5": {
        "state": "2033f82abfe5d737ee426cee5d92d1519ebbde21de0d90443d132c15de94383d",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "d8745ad8d2fb9d01beada52750b2a0bd8b56f788fb57e7a4ad6fb7a621de4ad2",
        "synth": "8a09753eae647fc878abd156b9f598b6519d9b49309ad6073400e393cc0e20dd",
    },
    "h31_b1": {
        "state": "d4a8ccc54657e6fb1299df301c12e9012f96fecdcc24c926e569f8c3fcbdb0b5",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "569b00b1fbe89d160787f9f223713879bedd39fb47bab3bb34a784dad0df9d02",
        "synth": "8a09753eae647fc878abd156b9f598b6519d9b49309ad6073400e393cc0e20dd",
    },
}

# --- M1a -----------------------------------------------------------------------------------------------------------
UPSTREAM_REPO = "ydqmkkx/ShallowFlowMatching-TTS"
UPSTREAM_COMMIT = "4b8b06d635f7063bfe2c3c4ba1cdafd68d2b3205"
UPSTREAM_PREFIX = "Matcha-TTS-sfm/matcha/"
UPSTREAM_BLOBS = {  # gh api repos/<repo>/contents/<prefix><path>?ref=<commit> --jq .sha (M1 brief §1 prefixes)
    "models/components/flow_matching.py": "e959e57af466862e7c831390e7b33e54f8e69d40",
    "models/components/text_encoder.py": "8e7ecdd53219176cd73d951a6ae496b47a1638f8",
    "models/matcha_tts.py": "f8a9a34d7199a0196919300f3b5b0e02e2d055ce",
    "models/components/decoder.py": "860b76a40d40a3b2c3c9519494980911b5acd49b",
}
SIGMA_MIN = 1e-4
M1A_SEEDS = (11, 12)
M1A_ALPHAS = (1.0, 2.5)
M1A_PINNED = {"n_timesteps": 10, "temperature": 0.667}
# computed by `python tests/test_m1.py m1a <upstream dir>` (bitwise equality to upstream asserted first, every case):
# staria, bogdan/ro-tts-matcha:latest, CPU, torch 2.6.0a0+df5bbc09d1.nv24.12, torchdiffeq 0.2.5 (throwaway env),
# 2026-12-06. Every case, (iii) included, was bitwise equal to upstream, so no tolerance was needed.
# Scope (REVIEW collab/review 59d9d41): these reproduce only in that image (stock torch 2.6.0+cpu gives other hashes),
# and they cover fp32 on the CPU only, synthesis at batch 1 (the loss cases at batch 3 and 1); nothing fp16 or batched.
M1A_SHA256 = {
    "loss/3": "00601ce22da35ea92402719aae1bf674fe6b0b7ffcbd8ed050cdb5d1f04626f7",
    "loss/1": "4105cdfecb0eaef9527b7510e7346713762416063609f74ed717bf25ffd50f19",
    "smooth": "1f61950dd89c8047a786dd8fa556dc8211cec608f31d39691c92d048717c893c",
    "sample/1.0": "4e043b2ff20c8dc5efd1593eb141820f95964318b085738150a00569e9b61f6b",
    "sample/2.5": "973cd301d639743f2e9fc68a02ef2783bc8c87c59c17f54ce405f861271a3a87",
    "model": "5e95abf0cb7582cef86a5e8b9d3339035c6246a3287b403fe1797e5da080443b",
}

M1_ARMS = {"round3_m1": "sfm", "round3_m1_abl": "abl"}
NEW = ("encoder.proj_mu.", "encoder.proj_sfm.")
NEW_KEYS = {
    "encoder.proj_mu.weight", "encoder.proj_mu.bias",
    *(f"encoder.proj_sfm.{m}.{p}" for m in ("conv_1", "conv_2", "proj") for p in ("weight", "bias")),
    *(f"encoder.proj_sfm.{m}.{p}" for m in ("norm_1", "norm_2") for p in ("gamma", "beta")),
}  # fmt: skip
LOSS_KEYS = {
    "sfm": ["dur_loss", "prior_loss", "sfm_loss", "coarse_loss", "mu_loss", "t_loss", "sigma_loss"],
    "abl": ["dur_loss", "prior_loss", "diff_loss", "coarse_loss"],
}
STAT_KEYS = {
    "sfm": {"sfm/t_hat", "sfm/t_h", "sfm/sigma2_hat", "sfm/sigma2_h", "sfm/delta", "sfm/delta_gt_1"},
    "abl": set(),
}
SAMPLING_SEED = 7
WORD_DATA = (
    "+data.word_features={source: ro_bert_cased, revision: 37fb0ffb4bc4f7c4cde429626775685fb18f234f, "
    "do_lower_case: false, strip_accents: false, layers: [9, 10, 11, 12], pool: mean_nonpunct, context: sentence, "
    f"zscore_stats: '{'a' * 64}', cache_key: '{'b' * 64}', train_shard: '/tmp/none.safetensors', "
    "valid_shard: '/tmp/none.safetensors'}"
)
BLOCK = "{mode: sfm, smoothing_layers: 1, head_filter_channels: 256, head_kernel_size: 3, head_p_dropout: 0.1}"


def _sha_tensors(named: dict) -> str:
    return fingerprint(sorted(named.items()))


def _heads(arm: str, *extra: str) -> dict:
    """The SFM heads' state_dict entries of ``arm`` built at seed 1 (plus ``extra`` overrides)."""
    return {k: v for k, v in build_arm(arm, *extra)[1].state_dict().items() if k.startswith(NEW)}


def _train_batch(arm="round1_spk"):
    return batch_for(arm) | {"durations": None}


# === D0 ============================================================================================================


@pytest.mark.parametrize("arm", list(D0_BASE))
def test_d0_flag_off_is_the_base_commit(arm):
    assert probe(arm) == D0_BASE[arm]


@pytest.mark.parametrize("arm", list(D0_BASE))
def test_d0_existing_arms_have_no_sfm(arm):
    c, model, _ = build_arm(arm)
    assert "sfm" not in c.model_dump(mode="json", by_alias=True)["model"]
    assert c.model.sfm is None and model.sfm is None
    assert model.encoder.smoothing_layers == 0 and model.encoder.proj_mu is None and model.encoder.proj_sfm is None
    assert not any(k.startswith(NEW) for k in model.state_dict())


def test_d0_default_model_config_gains_no_key():
    assert "sfm" not in (ROOT / "configs" / "model" / "matcha.yaml").read_text()


# === D0b ===========================================================================================================


def _cuda_rng():
    return [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_d0b_every_existing_parameter_and_the_rng_are_r1spks(arm):
    _, m1, rng_m1 = build_arm(arm)
    cuda_m1 = _cuda_rng()
    _, base, rng_base = build_arm("round1_spk")
    cuda_base = _cuda_rng()
    a, b = m1.state_dict(), base.state_dict()
    assert {k for k in a if k.startswith(NEW)} == NEW_KEYS
    assert [k for k in a if not k.startswith(NEW)] == list(b)
    for k, v in b.items():
        assert a[k].dtype == v.dtype and torch.equal(a[k], v), k
    assert torch.equal(rng_m1, rng_base)
    assert len(cuda_m1) == len(cuda_base) and all(torch.equal(x, y) for x, y in zip(cuda_m1, cuda_base, strict=True))
    assert a["encoder.proj_sfm.proj.weight"].shape == (82, 256, 1) and a["encoder.proj_mu.weight"].shape == (80, 256, 1)
    assert m1.sfm == M1_ARMS[arm]
    est = m1.decoder.estimator  # the build rule: R1-spk's width (2 x 80 + 64), so a 224-wide time embedding
    assert est.in_channels == 224 and est.time_embeddings.dim == 224


def test_d0b_m1_and_m1_abl_heads_are_bitwise_equal():
    heads = [_heads(arm) for arm in M1_ARMS]
    assert heads[0].keys() == heads[1].keys() == NEW_KEYS
    for k in NEW_KEYS:
        assert torch.equal(heads[0][k], heads[1][k]), k


def test_d0b_heads_follow_the_derived_seed():
    head, other = _heads("round3_m1"), _heads("round3_m1", "seed=2")
    assert not torch.equal(head["encoder.proj_sfm.conv_1.weight"], other["encoder.proj_sfm.conv_1.weight"])
    assert not torch.equal(head["encoder.proj_mu.weight"], other["encoder.proj_mu.weight"])
    # stock defaults from the derived seed: the same modules built after seeding the CPU generator directly
    torch.default_generator.manual_seed(m1_init_seed(1))
    proj_mu = torch.nn.Conv1d(256, 80, 1)
    proj_sfm = DurationPredictor(256, 256, 3, 0.1, out_channels=82)
    plain = {f"encoder.proj_mu.{k}": v for k, v in proj_mu.state_dict().items()}
    plain |= {f"encoder.proj_sfm.{k}": v for k, v in proj_sfm.state_dict().items()}
    assert plain.keys() == head.keys()
    for k, v in plain.items():
        assert torch.equal(head[k], v), k
    # and build_sfm_heads leaves the global RNG where it was
    torch.manual_seed(3)
    before = torch.get_rng_state()
    build_sfm_heads(m1_init_seed(1), 256, 80, 256, 3, 0.1)
    assert torch.equal(before, torch.get_rng_state())


# === M1a: upstream parity ==========================================================================================


def git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _exec_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_upstream(root: Path) -> SimpleNamespace:
    """Upstream's four files under ``root`` (laid out as ``<root>/<path>`` for the ``UPSTREAM_BLOBS`` paths, i.e. the
    contents of ``Matcha-TTS-sfm/matcha/``), each accepted only at its git blob. flow_matching.py imports torchdiffeq
    and this fork's ``Decoder`` (replaced by the stub in every comparison); text_encoder.py imports this fork's
    ``matcha.utils``; matcha_tts.py is executed with its ``flow_matching``/``text_encoder`` imports pointed at the
    upstream copies. decoder.py is checked and not executed (no comparison needs it: the estimator is the stub)."""
    for rel, blob in UPSTREAM_BLOBS.items():
        got = git_blob_sha(root / rel)
        if got != blob:
            raise ValueError(f"{root / rel}: git blob {got} != {blob} ({UPSTREAM_PREFIX}{rel} at {UPSTREAM_COMMIT})")
    fm = _exec_module("m1_upstream_flow_matching", root / "models/components/flow_matching.py")
    te = _exec_module("m1_upstream_text_encoder", root / "models/components/text_encoder.py")
    names = ("matcha.models.components.flow_matching", "matcha.models.components.text_encoder")
    saved = {n: sys.modules[n] for n in names}
    sys.modules[names[0]], sys.modules[names[1]] = fm, te
    try:
        mt = _exec_module("m1_upstream_matcha_tts", root / "models/matcha_tts.py")
    finally:
        sys.modules.update(saved)
    assert mt.CFM is fm.CFM and mt.TextEncoder is te.TextEncoder
    return SimpleNamespace(fm=fm, te=te, mt=mt)


def upstream_root() -> Path | None:
    value = os.environ.get("M1_UPSTREAM_DIR")
    return Path(value) if value else None


class Stub(torch.nn.Module):
    """The shared stub estimator of M1a: a small deterministic velocity field, linear in x, a sinusoid of t and a
    speaker term, masked. ``Ours``/``Theirs`` wrap it in this fork's and upstream's call signatures."""

    def __init__(self, n_feats=80, spk_dim=64, seed=99):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(0.1 * torch.randn(n_feats, n_feats, generator=g))
        self.a = torch.nn.Parameter(torch.randn(n_feats, generator=g))
        self.s = torch.nn.Parameter(0.1 * torch.randn(n_feats, spk_dim, generator=g))

    def velocity(self, x, mask, t, spks):
        t = t.reshape(-1, 1, 1)
        v = torch.einsum("oc,bct->bot", self.w, x) + self.a.view(1, -1, 1) * torch.sin(3.0 * t)
        if spks is not None:
            v = v + torch.matmul(spks, self.s.t()).unsqueeze(-1)
        return v * mask


class Ours(torch.nn.Module):
    def __init__(self, stub):
        super().__init__()
        self.stub = stub

    def forward(self, x, mask, mu, t, spks=None, cond=None):
        return self.stub.velocity(x, mask, t, spks)


class Theirs(torch.nn.Module):
    def __init__(self, stub):
        super().__init__()
        self.stub = stub

    def forward(self, t, x, mask, spks=None, cond=None):
        return self.stub.velocity(x, mask, t, spks)


def _cfm_params():
    return SimpleNamespace(solver="euler", sigma_min=SIGMA_MIN)


def _cfm(estimator, n_spks=16, cls=BASECFM):
    """A bare ``BASECFM`` (``cls``: ours or upstream's) with ``estimator`` in place of the decoder."""
    cfm = cls(n_feats=80, cfm_params=_cfm_params(), n_spks=n_spks, spk_emb_dim=64)
    cfm.estimator = estimator
    return cfm


def our_cfm(stub):
    return _cfm(Ours(stub))


def their_cfm(up, stub):
    return _cfm(Theirs(stub), cls=up.fm.BASECFM)


def m1a_inputs(batch: int):
    """x1: a masked target; X_h = c x1 + s n per item (c, s = (.5, .4), (.9, .4), (.3, .2): the second item has
    sqrt(sigma2_h) + (1 - sigma_min) t_h > 1, so Delta clamps); t_hat, log sigma2_hat (B, 1, 1); speaker vectors."""
    g = torch.Generator().manual_seed(41)
    lengths = torch.tensor([40, 24, 33]) if batch == 3 else torch.tensor([37])
    t_max = int(lengths.max())
    mask = (torch.arange(t_max)[None, :] < lengths[:, None]).float().unsqueeze(1)
    x1 = 2.0 * torch.randn(batch, 80, t_max, generator=g) * mask
    c = torch.tensor([0.5, 0.9, 0.3][:batch]).view(-1, 1, 1)
    s = torch.tensor([0.4, 0.4, 0.2][:batch]).view(-1, 1, 1)
    xp = (c * x1 + s * torch.randn(batch, 80, t_max, generator=g)) * mask
    tp = 0.2 + 0.6 * torch.rand(batch, 1, 1, generator=g)
    logsigma_p = math.log(0.05) + 0.5 * torch.randn(batch, 1, 1, generator=g)
    spks = torch.randn(batch, 64, generator=g)
    return x1, mask, xp, tp, logsigma_p, spks


UP_LOSS = {"fm_loss": "sfm_loss", "mu_loss": "mu_loss", "t_loss": "t_loss", "sigma_loss": "sigma_loss"}
UP_VALUE = {
    "th": "sfm/t_h",
    "tp": "sfm/t_hat",
    "sigma_h": "sfm/sigma2_h",
    "sigma_p": "sfm/sigma2_hat",
    "Delta": "sfm/delta",
}


def _our_loss(cfm, x1, mask, xp, tp, logsigma_p, spks):
    losses, stats = cfm.compute_loss_sfm(x1, mask, xp, tp, logsigma_p, spks=spks)
    return losses, {k: v for k, v in stats.items() if k in UP_VALUE.values()}


def _their_loss(cfm, x1, mask, xp, tp, logsigma_p, spks):
    losses, values = cfm.compute_loss(x1, mask, [xp, tp, logsigma_p], spks=spks)
    return {UP_LOSS[k]: v for k, v in losses.items()}, {UP_VALUE[k]: v for k, v in values.items()}


def m1a_loss_outputs(cfm, call, stub, batch: int) -> dict:
    """(i): the four losses, the values, the RNG state after, and the gradients of their sum (fixed order) for X_h,
    t_hat, log sigma2_hat and the stub's parameters, for each seed."""
    x1, mask, xp0, tp0, ls0, spks = m1a_inputs(batch)
    out = {}
    for s in M1A_SEEDS:
        xp, tp, ls = (v.clone().requires_grad_() for v in (xp0, tp0, ls0))
        stub.zero_grad(set_to_none=True)
        torch.manual_seed(s)
        losses, values = call(cfm, x1, mask, xp, tp, ls, spks)
        out[f"{s}/rng"] = torch.get_rng_state()
        assert set(losses) == set(UP_LOSS.values())
        total = losses["sfm_loss"] + losses["mu_loss"] + losses["t_loss"] + losses["sigma_loss"]
        total.backward()
        out |= {f"{s}/loss/{k}": v.detach() for k, v in losses.items()}
        out |= {f"{s}/value/{k}": v.detach() for k, v in values.items()}
        out |= {f"{s}/grad/{k}": v.grad.clone() for k, v in (("xp", xp), ("tp", tp), ("logsigma_p", ls))}
        out |= {f"{s}/grad/stub.{n}": p.grad.clone() for n, p in stub.named_parameters()}
    return out


ENC_PARAMS = SimpleNamespace(
    n_feats=80, n_channels=192, filter_channels=768, filter_channels_dp=256, n_heads=2, n_layers=6, kernel_size=3,
    p_dropout=0.1, spk_emb_dim=64, n_spks=16, prenet=True,
)  # fmt: skip
DP_PARAMS = SimpleNamespace(filter_channels_dp=256, kernel_size=3, p_dropout=0.1)


def _to_upstream(name: str) -> str:
    return name.replace("proj_m.", "proj_align.", 1) if name.startswith("proj_m.") else name


def _to_ours(name: str) -> str:
    """Upstream's parameter name as this fork's (``proj_align`` is ``proj_m``), with or without ``encoder.``."""
    return (
        name.replace("proj_align.", "proj_m.", 1) if name.startswith(("encoder.proj_align.", "proj_align.")) else name
    )


def text_encoders(up):
    """Our TextEncoder with the SFM heads (seed 20261206) and upstream's, loaded strictly with our weights
    (``proj_m`` is upstream's ``proj_align``)."""
    torch.manual_seed(20261206)
    ours = TextEncoder("RoPE Encoder", ENC_PARAMS, DP_PARAMS, 178, 16, 64)
    ours.add_sfm_heads(20261207, 256, 3, 0.1)
    theirs = up.te.TextEncoder("RoPE Encoder", ENC_PARAMS, DP_PARAMS, 178, 16, 64) if up is not None else None
    if theirs is not None:
        theirs.load_state_dict({_to_upstream(k): v for k, v in ours.state_dict().items()}, strict=True)
    return ours, theirs


def _upsample(h, durations, x_mask, y_mask):
    from matcha.utils.model import generate_path

    attn = generate_path(durations.float(), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1))
    return torch.matmul(attn.transpose(1, 2), h.transpose(1, 2)).transpose(1, 2)


def smooth_inputs():
    g = torch.Generator().manual_seed(43)
    x_lengths = torch.tensor([11, 7, 9])
    x = torch.randint(1, 178, (3, 11), generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
    durations = torch.randint(1, 6, (3, 11), generator=g)
    durations = durations * (torch.arange(11)[None, :] < x_lengths[:, None])
    y_lengths = durations.sum(1)
    spks = torch.randn(3, 64, generator=g)
    return x, x_lengths, durations, y_lengths, spks


def m1a_smooth_outputs(enc, upstream: bool) -> dict:
    """(ii): the 5-layer phone-rate forward and ``forward_smooth`` on its upsampled output, train (two seeds) and eval;
    every output, the RNG state after, and the gradients of a fixed random weighting of the outputs for every parameter
    (by our name) and the speaker input."""
    from matcha.utils.model import sequence_mask

    x, x_lengths, durations, y_lengths, spks0 = smooth_inputs()
    names = {n: _to_ours(n) if upstream else n for n, _ in enc.named_parameters()}
    out = {}
    for mode, s in (("train", 11), ("train", 12), ("eval", 11)):
        enc.train(mode == "train")
        enc.zero_grad(set_to_none=True)
        spks = spks0.clone().requires_grad_()
        torch.manual_seed(s)
        if upstream:
            h, mu, logw, x_mask = enc(x, x_lengths, spks)
        else:
            mu, logw, x_mask, h = enc(x, x_lengths, spks)
        y_mask = sequence_mask(y_lengths, int(y_lengths.max())).unsqueeze(1).float()
        h_y = _upsample(h, durations, x_mask, y_mask)
        if upstream:
            x_g, (xp, tp, ls) = enc.forward_smooth(h_y, y_mask)
        else:
            x_g, xp, tp, ls = enc.forward_smooth(h_y, y_mask)
        named = {"h": h, "mu": mu, "logw": logw, "x_mask": x_mask, "x_g": x_g, "xp": xp, "tp": tp, "logsigma_p": ls}
        g = torch.Generator().manual_seed(47)
        total = sum((v * torch.randn(v.shape, generator=g)).sum() for k, v in sorted(named.items()) if k != "x_mask")
        total.backward()
        key = f"{mode}/{s}"
        out[f"{key}/rng"] = torch.get_rng_state()
        out |= {f"{key}/out/{k}": v.detach() for k, v in named.items()}
        out[f"{key}/grad/spks"] = spks.grad.clone()
        out |= {f"{key}/grad/{names[n]}": p.grad.clone() for n, p in enc.named_parameters() if p.grad is not None}
    return out


def sample_inputs():
    """Batch 1: t_hat 0.3, sigma2_hat 0.04, so alpha 1 gives Delta 1 and alpha 2.5 gives Delta 1.25 (clamped)."""
    _, mask, xp, _, _, spks = m1a_inputs(1)
    return xp, torch.full((1, 1, 1), 0.3), torch.full((1, 1, 1), math.log(0.04)), mask, spks


def m1a_sample_ours(cfm, alpha: float) -> dict:
    """(iii), ours: the start state, t~ and the endpoint from a generator per seed; ``sample_sfm`` must equal the
    pieces."""
    xp, tp, ls, mask, spks = sample_inputs()
    out = {}
    for s in M1A_SEEDS:
        noise = torch.randn(xp.shape, generator=torch.Generator().manual_seed(s))
        x0 = noise * M1A_PINNED["temperature"]
        start, t_start, info = cfm.sfm_start(xp, tp, ls, x0, alpha)
        end = cfm.solve_euler_sfm(start, t_start, M1A_PINNED["n_timesteps"], mask, spks)
        whole, info2 = cfm.sample_sfm(
            xp, tp, ls, mask, M1A_PINNED["n_timesteps"], M1A_PINNED["temperature"], alpha,
            torch.Generator().manual_seed(s), spks=spks,
        )  # fmt: skip
        assert torch.equal(whole, end) and all(torch.equal(info[k], info2[k]) for k in info)
        out |= {f"{s}/start": start, f"{s}/t_tilde": info["t_tilde"], f"{s}/end": end}
    return out


def m1a_sample_theirs(cfm, alpha: float) -> dict:
    xp, tp, ls, mask, spks = sample_inputs()
    out = {}
    for s in M1A_SEEDS:
        torch.manual_seed(s)
        trajectory, t_tilde, _ = cfm(
            [xp, tp, ls], mask, M1A_PINNED["n_timesteps"], temperature=M1A_PINNED["temperature"], alpha=alpha,
            solver="euler", spks=spks,
        )  # fmt: skip
        assert trajectory.shape[0] == M1A_PINNED["n_timesteps"] + 1
        out |= {f"{s}/start": trajectory[0], f"{s}/t_tilde": torch.tensor([t_tilde]), f"{s}/end": trajectory[-1]}
    return out


def _durations(b):
    """MAS-free durations for the probe batch (x_lengths 11, 7, 9; y_lengths 40, 24, 33): every frame to a token."""
    d = torch.zeros(3, 1, 11, dtype=torch.long)
    for i, (n, frames) in enumerate(zip(b["x_lengths"].tolist(), b["y_lengths"].tolist(), strict=True)):
        d[i, 0, :n] = frames // n
        d[i, 0, : frames % n] += 1
    return d


def model_pair(up, stub):
    """Our round3_m1 model (seed 1) and upstream's ``MatchaTTS`` with our encoder and speaker weights, both estimators
    the stub, both on precomputed durations (MAS is not ported)."""
    _, ours, _ = build_arm("round3_m1")
    ours.decoder.estimator = Ours(stub)
    ours.use_precomputed_durations = True
    if up is None:
        return ours, None
    c = arm_cfg("round3_m1").model
    enc = SimpleNamespace(
        encoder_type=c.encoder.encoder_type, encoder_params=ENC_PARAMS, duration_predictor_params=DP_PARAMS
    )
    theirs = up.mt.MatchaTTS(
        n_vocab=178, n_spks=16, spk_emb_dim=64, n_feats=80, encoder=enc, decoder=c.decoder.model_dump(),
        cfm=_cfm_params(), data_statistics=c.data_statistics.model_dump(), out_size=None,
        use_precomputed_durations=True,
    )  # fmt: skip
    theirs.decoder.estimator = Theirs(stub)
    theirs.spk_emb.load_state_dict(ours.spk_emb.state_dict(), strict=True)
    enc_state = {k.removeprefix("encoder."): v for k, v in ours.state_dict().items() if k.startswith("encoder.")}
    theirs.encoder.load_state_dict({_to_upstream(k): v for k, v in enc_state.items()}, strict=True)
    return ours, theirs


def m1a_model_outputs(model, upstream: bool, stub) -> dict:
    """(iv): train mode, seeds 11 and 12: the seven losses, the values, the RNG state after, and every gradient of
    their sum (fixed order) by our parameter name; eval mode: the batch-1 synthesis at alpha 1 and 2.5 (upstream from
    the global seed, ours from a generator with the same seed)."""
    b = _train_batch()
    durations = _durations(b)
    order = ["dur_loss", "prior_loss", "sfm_loss", "coarse_loss", "mu_loss", "t_loss", "sigma_loss"]
    names = {n: _to_ours(n) if upstream else n for n, _ in model.named_parameters()}
    out = {}
    for s in M1A_SEEDS:
        model.train()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(s)
        if upstream:
            losses, values = model(b["x"], b["x_lengths"], b["y"], b["y_lengths"], spks=b["spks"], durations=durations)
            losses = {("sfm_loss" if k == "fm_loss" else k): v for k, v in losses.items()}
            values = {UP_VALUE[k]: v for k, v in values.items()}
        else:
            losses, values = model.get_losses_and_stats(b | {"durations": durations})
            values = {k: v for k, v in values.items() if k in UP_VALUE.values()}
        assert set(losses) == set(order)
        out[f"{s}/rng"] = torch.get_rng_state()
        sum(losses[k] for k in order).backward()
        out |= {f"{s}/loss/{k}": v.detach() for k, v in losses.items()}
        out |= {f"{s}/value/{k}": v.detach() for k, v in values.items()}
        out |= {f"{s}/grad/{names[n]}": p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.eval()
    for alpha in M1A_ALPHAS:
        for s in M1A_SEEDS:
            args = (b["x"][:1], b["x_lengths"][:1], M1A_PINNED["n_timesteps"], M1A_PINNED["temperature"])
            if upstream:
                torch.manual_seed(s)
                res, t_tilde, _ = model.synthesise(*args, alpha=alpha, solver="euler", spks=b["spks"][:1])
                mel = res["mel"]
            else:
                res = model.synthesise(
                    *args, spks=b["spks"][:1], generator=torch.Generator().manual_seed(s), alpha=alpha
                )
                mel, t_tilde = res["decoder_outputs"], float(res["sfm"]["t_tilde"][0])
            key = f"synth/{alpha}/{s}"
            out |= {f"{key}/mel": mel, f"{key}/t_tilde": torch.tensor([t_tilde])}
            out |= {f"{key}/{k}": res[k] for k in ("encoder_outputs", "attn", "mel_lengths")}
    return out


def _compare(a: dict, b: dict, what: str) -> None:
    assert a.keys() == b.keys(), (what, sorted(set(a) ^ set(b)))
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]), f"{what}: {k}"


def _diffs(a: dict, b: dict) -> dict:
    """Largest absolute difference per key (the dry run's numbers); NaN where shapes or keys differ."""
    out = {}
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b or a[k].shape != b[k].shape:
            out[k] = float("nan")
        else:
            out[k] = float((a[k].double() - b[k].double()).abs().max()) if a[k].numel() else 0.0
    return out


def m1a_ours() -> dict:
    """Our M1a outputs, per pinned case (no upstream needed)."""
    stub = Stub()
    cfm = our_cfm(stub)
    out = {f"loss/{b}": m1a_loss_outputs(cfm, _our_loss, stub, b) for b in (3, 1)}
    out["smooth"] = m1a_smooth_outputs(text_encoders(None)[0], upstream=False)
    out |= {f"sample/{a}": m1a_sample_ours(cfm, a) for a in M1A_ALPHAS}
    out["model"] = m1a_model_outputs(model_pair(None, stub)[0], False, stub)
    return out


def m1a_theirs(up) -> dict:
    stub = Stub()
    cfm = their_cfm(up, stub)
    out = {f"loss/{b}": m1a_loss_outputs(cfm, _their_loss, stub, b) for b in (3, 1)}
    out["smooth"] = m1a_smooth_outputs(text_encoders(up)[1], upstream=True)
    out |= {f"sample/{a}": m1a_sample_theirs(cfm, a) for a in M1A_ALPHAS}
    out["model"] = m1a_model_outputs(model_pair(up, stub)[1], True, stub)
    return out


@pytest.fixture(scope="module")
def upstream():
    root = upstream_root()
    if root is None:
        pytest.skip("upstream SFM files not given (M1_UPSTREAM_DIR); the pinned hashes still run")
    pytest.importorskip("torchdiffeq", reason="upstream SFM's sampler needs torchdiffeq (throwaway env only)")
    return load_upstream(root)


@pytest.fixture(scope="module")
def m1a_pair(upstream):
    return m1a_ours(), m1a_theirs(upstream)


@pytest.mark.parametrize("case", list(M1A_SHA256))
def test_m1a_port_is_upstream_bit_for_bit(m1a_pair, case):
    ours, theirs = m1a_pair
    _compare(ours[case], theirs[case], case)
    assert _sha_tensors(ours[case]) == M1A_SHA256[case]


@pytest.fixture(scope="module")
def m1a_pinned():
    return m1a_ours()


@pytest.mark.parametrize("case", list(M1A_SHA256))
def test_m1a_outputs_pinned(m1a_pinned, case):
    """Our M1a outputs against ``M1A_SHA256``. The pins reproduce only in the staria container image
    (bogdan/ro-tts-matcha, NGC torch 2.6.0a0+df5bbc09d1.nv24.12, CPU; on stock torch 2.6.0+cpu REVIEW found them to
    differ), and they cover fp32 only, with batch-1 synthesis (the loss cases at batch 3 and 1): no fp16 and no batched
    synthesis (REVIEW collab/review 59d9d41)."""
    assert M1A_SHA256[case] is not None, "M1A_SHA256 not pinned yet: run `python tests/test_m1.py m1a <dir>`"
    assert _sha_tensors(m1a_pinned[case]) == M1A_SHA256[case]


def test_m1a_upstream_blobs_are_checked(tmp_path):
    for rel in UPSTREAM_BLOBS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("# not upstream\n")
    with pytest.raises(ValueError, match="git blob"):
        load_upstream(tmp_path)


# === M1a-info ======================================================================================================


def slot_weights(decoder):
    """The decoder's weights that read the mu slot (input channels n_feats..2 n_feats): its first block's convolution
    and residual 1x1 convolution."""
    resnet = decoder.estimator.down_blocks[0][0]
    return [resnet.block1.block[0].weight, resnet.res_conv.weight]


def m1a_info() -> dict:
    """With zeros in the mu slot, the estimator's output (eval, t in .1/.5/.9) and the M1 synthesis endpoint before and
    after re-randomising the slot's input weights: the largest absolute difference and whether they are bitwise
    equal."""
    _, model, _ = build_arm("round3_m1")
    model.eval()
    g = torch.Generator().manual_seed(53)
    x = torch.randn(2, 80, 48, generator=g)
    mask = (torch.arange(48)[None, :] < torch.tensor([48, 30])[:, None]).float().unsqueeze(1)
    spks = model.spk_emb(torch.tensor([0, 5]))
    tp, ls = torch.full((2, 1, 1), 0.3), torch.full((2, 1, 1), math.log(0.04))

    def outputs(decoder):
        with torch.inference_mode():
            est = {
                f"t{t}": decoder.estimator(x, mask, torch.zeros_like(x), torch.full((2,), t), spks)
                for t in (0.1, 0.5, 0.9)
            }
            mel, _ = decoder.sample_sfm(x, tp, ls, mask, 10, 0.667, 1.0, torch.Generator().manual_seed(7), spks=spks)
        return est | {"sample": mel}

    before = outputs(model.decoder)
    other = copy.deepcopy(model.decoder)
    gw = torch.Generator().manual_seed(59)
    with torch.no_grad():
        for w in slot_weights(other):
            w[:, 80:160] = torch.randn(w[:, 80:160].shape, generator=gw) * w[:, 80:160].std()
    changed = all(
        not torch.equal(a[:, 80:160], b[:, 80:160])
        for a, b in zip(slot_weights(model.decoder), slot_weights(other), strict=True)
    )
    after = outputs(other)
    return {
        "slot_weights_changed": changed,
        "max_abs_diff": _diffs(before, after),
        "bitwise_equal": {k: bool(torch.equal(before[k], after[k])) for k in before},
        "finite": all(bool(torch.isfinite(v).all()) for v in [*before.values(), *after.values()]),
    }


def test_m1a_info_runs():
    """Informational (the tolerance comes after the dry run): only the preconditions are asserted here."""
    info = m1a_info()
    assert info["slot_weights_changed"] and info["finite"], info


# === M1b: analytic checks ==========================================================================================


class Field(torch.nn.Module):
    """An analytic velocity field in this fork's estimator signature: zero, or the exact OT-CFM velocity of a point-mass
    target y, v(x, t) = (y - (1 - sigma_min) x) / (1 - (1 - sigma_min) t), per item."""

    def __init__(self, y=None):
        super().__init__()
        self.y = y

    def forward(self, x, mask, mu, t, spks=None, cond=None):
        if self.y is None:
            return torch.zeros_like(x)
        t = t.reshape(-1, 1, 1)
        return (self.y - (1 - SIGMA_MIN) * x) / (1 - (1 - SIGMA_MIN) * t) * mask


def _field_cfm(y=None):
    return _cfm(Field(y), n_spks=1)


@pytest.mark.parametrize(("c", "s"), [(0.4, 0.3), (0.9, 0.3)], ids=["no-clamp", "clamp"])
def test_m1b_projection_recovers_t_and_sigma(c, s):
    g = torch.Generator().manual_seed(61)
    y = torch.randn(1, 80, 4000, generator=g)
    xp = c * y + s * torch.randn(1, 80, 4000, generator=g)
    mask = torch.ones(1, 1, 4000)
    torch.manual_seed(0)
    losses, stats = _field_cfm().compute_loss_sfm(y, mask, xp, torch.full((1, 1, 1), 0.5), torch.zeros(1, 1, 1))
    delta = max(s + (1 - SIGMA_MIN) * c, 1.0)
    assert abs(stats["sfm/delta"].item() - delta) < 0.01
    assert stats["sfm/delta_gt_1"].item() == (1.0 if delta > 1 else 0.0)
    if delta == 1.0:
        assert stats["sfm/delta"].item() == 1.0
    assert abs(stats["sfm/t_h"].item() - c / delta) < 0.01
    assert abs(stats["sfm/sigma2_h"].item() - s**2 / delta**2) < 0.005
    torch.testing.assert_close(losses["mu_loss"], stats["sfm/sigma2_h"], rtol=1e-4, atol=0)


def test_m1b_euler_reaches_a_point_mass_target():
    g = torch.Generator().manual_seed(67)
    y = 2.0 * torch.randn(2, 80, 32, generator=g)
    xp = 0.5 * y + 0.3 * torch.randn(2, 80, 32, generator=g)
    tp = torch.tensor([0.3, 0.7]).view(2, 1, 1)
    ls = torch.log(torch.tensor([0.04, 0.01])).view(2, 1, 1)
    mask = torch.ones(2, 1, 32)
    cfm = _field_cfm(y)
    for alpha in (1.0, 2.5):
        x0 = 0.667 * torch.randn(2, 80, 32, generator=g)
        start, t_start, _ = cfm.sfm_start(xp, tp, ls, x0, alpha)
        end = cfm.solve_euler_sfm(start, t_start, 10, mask)
        z = (start - t_start * y) / (1 - (1 - SIGMA_MIN) * t_start)  # the start's noise coordinate on the OT path
        torch.testing.assert_close(end, y + SIGMA_MIN * z, rtol=1e-5, atol=1e-5)
        assert float((end - y).abs().max()) <= 1e-3 * float(z.abs().max()) + 1e-5


def test_m1b_delta_clamps_exactly_when_the_scaled_sum_exceeds_one():
    cfm = _field_cfm()
    tp = torch.linspace(0.01, 0.99, 25).repeat_interleave(4).view(-1, 1, 1)
    sigma2 = torch.tensor([1e-6, 0.0025, 0.04, 0.25]).repeat(25).view(-1, 1, 1)
    ls = torch.log(sigma2)
    xp = torch.ones(100, 80, 4)
    for alpha in (1.0, 1.5, 2.5, 4.0):
        value = alpha * (torch.sqrt(torch.exp(ls)) + (1 - SIGMA_MIN) * tp)
        _, t_start, info = cfm.sfm_start(xp, tp, ls, torch.zeros_like(xp), alpha)
        delta = info["delta"].view(-1, 1, 1)
        assert torch.equal(delta, torch.clamp(value, min=1.0))
        assert torch.equal(delta > 1, value > 1) and bool((value > 1).any()) and bool((value <= 1).any())
        assert torch.equal(t_start, alpha * tp / delta)
        sigma_tilde = torch.sqrt(alpha**2 * torch.exp(ls) / delta**2)
        clamped = (delta > 1).view(-1)
        edge = ((1 - SIGMA_MIN) * t_start + sigma_tilde).view(-1)[clamped]
        torch.testing.assert_close(edge, torch.ones_like(edge), rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="alpha >= 1"):
        cfm.sfm_start(xp, tp, ls, torch.zeros_like(xp), 0.5)


def test_m1b_start_state_is_the_closed_form():
    """REVIEW collab/review 59d9d41 note 3, on synthetic values (no manifest): ``sfm_start``'s noise coefficient and
    start state equal their closed form in float64, X_t~ = sqrt(max((1 - (1 - sigma_min) t~)^2 - sigma2~, 0)) x0 +
    alpha X_h / Delta, on items whose Delta is 1 (coefficients 0.26-0.89, far from their squares); a clamped item
    (Delta > 1) keeps at most the fp32 rounding residue (research/35 §5.3). Mutation: the coefficient squared (the
    sqrt dropped)."""
    cfm = _field_cfm()
    g = torch.Generator().manual_seed(71)
    tp = torch.tensor([0.3, 0.1, 0.6]).view(3, 1, 1)
    ls = torch.log(torch.tensor([0.04, 0.01, 0.09])).view(3, 1, 1)
    xp, x0 = torch.randn(3, 80, 8, generator=g), 0.667 * torch.randn(3, 80, 8, generator=g)
    for alpha, clamped in ((1.0, [False] * 3), (1.5, [False, False, True])):
        start, _, info = cfm.sfm_start(xp, tp, ls, x0, alpha)
        s2 = torch.exp(ls).double()
        delta = torch.clamp(alpha * (torch.sqrt(s2) + (1 - SIGMA_MIN) * tp.double()), min=1.0)
        assert (delta.reshape(-1) > 1).tolist() == clamped
        t_tilde, s2_tilde = alpha * tp.double() / delta, alpha**2 * s2 / delta**2
        coef = torch.sqrt(torch.clamp((1 - (1 - SIGMA_MIN) * t_tilde) ** 2 - s2_tilde, min=0.0))
        free = ~torch.tensor(clamped)
        assert bool((coef.reshape(-1)[free] > 0.25).all())
        torch.testing.assert_close(info["noise_coef"].double()[free], coef.reshape(-1)[free], rtol=1e-5, atol=1e-7)
        want = coef * x0.double() + alpha * xp.double() / delta
        torch.testing.assert_close(start.double()[free], want[free], rtol=1e-5, atol=1e-6)
        assert bool((info["noise_coef"][~free] <= 1e-3).all())


# === M1c: determinism ==============================================================================================


def _synth(model, b, *, item="m1c-item", alpha=None, generator=None):
    gen = torch.Generator().manual_seed(item_seed(SAMPLING_SEED, item)) if generator is None else generator
    return model.synthesise(
        b["x"], b["x_lengths"], n_timesteps=4, temperature=0.667, spks=b["spks"], generator=gen, alpha=alpha
    )


def _synth_named(out) -> dict:
    named = {k: v for k, v in out.items() if k not in ("rtf", "sfm")}
    named |= {f"sfm/{k}": v for k, v in out.get("sfm", {}).items() if isinstance(v, torch.Tensor)}
    return named


def _run_self(*argv: str) -> str:
    """This file's script mode ``argv`` in a fresh process; its last stdout line."""
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    res = subprocess.run(
        [sys.executable, str(Path(__file__)), *argv], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout.strip().splitlines()[-1]


def m1c_digest(arm: str) -> str:
    _, model, _ = build_arm(arm)
    model.eval()
    alpha = 2.5 if M1_ARMS[arm] == "sfm" else None
    return _sha_tensors(_synth_named(_synth(model, batch_for("round1_spk"), alpha=alpha)))


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_m1c_same_item_seed_same_mel_in_and_across_processes(arm):
    first, second = m1c_digest(arm), m1c_digest(arm)
    assert first == second
    assert _run_self("m1c", arm) == first


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_m1c_noise_is_the_item_seed_stream_and_the_global_rng_is_untouched(arm, monkeypatch):
    _, model, _ = build_arm(arm)
    model.eval()
    b = batch_for("round1_spk")
    seen = []
    if M1_ARMS[arm] == "sfm":
        original = model.decoder.sfm_start

        def spy(xp, tp, logsigma_p, x0, alpha):
            seen.append(x0.clone())
            return original(xp, tp, logsigma_p, x0, alpha)

        monkeypatch.setattr(model.decoder, "sfm_start", spy)
    else:
        original = model.decoder.solve_euler

        def spy(x, t_span, mu, mask, spks, cond):
            seen.append(x.clone())
            return original(x, t_span=t_span, mu=mu, mask=mask, spks=spks, cond=cond)

        monkeypatch.setattr(model.decoder, "solve_euler", spy)
    torch.manual_seed(1234)
    before = torch.get_rng_state()
    out = _synth(model, b, alpha=2.5 if M1_ARMS[arm] == "sfm" else None)
    assert torch.equal(before, torch.get_rng_state())
    assert len(seen) == 1
    assert seen[0].shape[:2] == (3, 80) and seen[0].shape[-1] >= out["attn"].shape[-1]  # the padded length
    expected = torch.randn(seen[0].shape, generator=torch.Generator().manual_seed(item_seed(SAMPLING_SEED, "m1c-item")))
    assert torch.equal(seen[0], expected * 0.667)


def test_m1c_m1_synthesis_needs_a_generator_and_alpha_is_m1s():
    _, m1, _ = build_arm("round3_m1")
    _, abl, _ = build_arm("round3_m1_abl")
    _, spk, _ = build_arm("round1_spk")
    b = batch_for("round1_spk")
    for m in (m1, abl, spk):
        m.eval()
    args = (b["x"], b["x_lengths"], 3, 0.667, b["spks"])
    with pytest.raises(ValueError, match="generator"):
        m1.synthesise(*args)
    for m in (abl, spk):
        with pytest.raises(ValueError, match="alpha"):
            m.synthesise(*args, generator=torch.Generator().manual_seed(1), alpha=2.5)
    with pytest.raises(ValueError, match="explicit alpha"):  # THESIS ruling (research/35 §5.2): no default
        m1.synthesise(*args, generator=torch.Generator().manual_seed(1))
    for bad in (0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite alpha >= 1"):
            m1.synthesise(*args, generator=torch.Generator().manual_seed(1), alpha=bad)
    with pytest.raises(TypeError, match="Generator"):
        m1.decoder.sample_sfm(
            torch.zeros(1, 80, 4), torch.zeros(1, 1, 1), torch.zeros(1, 1, 1), torch.ones(1, 1, 4), 2, 0.667, 1.0, None
        )


def test_alpha_must_be_finite_and_at_least_one():
    """Review nit 2b: NaN and inf passed ``alpha < 1`` / ``float(alpha) >= 1``; every entry now refuses them."""
    assert check_sfm_alpha(1) == 1.0 and check_sfm_alpha(2.5) == 2.5
    for bad in (float("nan"), float("inf"), float("-inf"), 0.5, 0, -1, True, "2", None):
        with pytest.raises(ValueError, match="finite alpha >= 1"):
            check_sfm_alpha(bad)
    cfm = _field_cfm()
    xp, tp, ls = torch.ones(1, 80, 4), torch.full((1, 1, 1), 0.3), torch.full((1, 1, 1), math.log(0.04))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite alpha >= 1"):
            cfm.sfm_start(xp, tp, ls, torch.zeros_like(xp), bad)


def test_alpha_takes_numpy_reals():
    """REVIEW collab/review 59d9d41 note 5: any real non-bool number is an alpha, numpy's scalars included (np.float32
    is no ``float`` subclass), with the same range checks. Mutation: back to ``isinstance(alpha, (int, float))``."""
    import numpy as np

    for good, want in ((np.float32(2.5), 2.5), (np.float64(1.0), 1.0), (np.int64(2), 2.0), (np.float16(1.5), 1.5)):
        got = check_sfm_alpha(good)
        assert type(got) is float and got == want, good
    for bad in (np.float32("nan"), np.float32("inf"), np.float32(0.5), np.int64(0), np.bool_(True)):
        with pytest.raises(ValueError, match="finite alpha >= 1"):
            check_sfm_alpha(bad)


def test_legacy_synthesis_entry_points_refuse_m1():
    """Review nit 2a: the entry points that call ``synthesise`` without a generator or an alpha (the CLI, the ONNX
    export, the Lightning validation plot; the Gradio app the same way, by reading) refuse an M1 model with a clear
    error; M1-abl and R1-spk pass the check. The ONNX module sets global seeds at import, so it is checked in a
    subprocess (``python tests/test_m1.py legacy-refusals``)."""
    from matcha import cli

    _, m1, _ = build_arm("round3_m1")
    for arm in ("round3_m1_abl", "round1_spk"):
        build_arm(arm)[1].refuse_m1("test")  # passes
    for fn in (cli.batched_synthesis, cli.unbatched_synthesis):
        with pytest.raises(ValueError, match=f"matcha.cli.{fn.__name__}: an M1"):
            fn(SimpleNamespace(), "cpu", m1, None, None, ["x"], None)
    with pytest.raises(ValueError, match="on_validation_end: an M1"):
        m1.on_validation_end()
    app = (ROOT / "matcha" / "app.py").read_text()  # importing app.py starts Gradio and loads checkpoints
    body = app[app.index("def synthesise_mel(") :]
    assert body.index('model.refuse_m1("matcha.app.synthesise_mel")') < body.index("model.synthesise(")
    assert json.loads(_run_self("legacy-refusals")) == {
        "round3_m1": "matcha.onnx.export.get_exportable_module: an M1",
        "round3_m1_abl": "ok",
        "round1_spk": "ok",
    }


def legacy_refusals() -> dict:
    from matcha.onnx.export import get_exportable_module

    out = {}
    for arm in ("round3_m1", "round3_m1_abl", "round1_spk"):
        model = build_arm(arm)[1]
        try:
            get_exportable_module(model, None, 4)
            out[arm] = "ok"
        except ValueError as exc:
            out[arm] = str(exc)[: len("matcha.onnx.export.get_exportable_module: an M1")]
    return out


def test_heads_need_one_smoothing_layer_and_an_encoder_layer():
    """Review nit 2d: the two refusals of ``add_sfm_heads`` name their own cause."""
    enc = TextEncoder("RoPE Encoder", ENC_PARAMS, DP_PARAMS, 178, 16, 64)
    with pytest.raises(ValueError, match="one smoothing layer"):
        enc.add_sfm_heads(1, 256, 3, 0.1, smoothing_layers=2)
    empty = TextEncoder("RoPE Encoder", SimpleNamespace(**(vars(ENC_PARAMS) | {"n_layers": 0})), DP_PARAMS, 178, 16, 64)
    with pytest.raises(ValueError, match="the encoder has 0"):
        empty.add_sfm_heads(1, 256, 3, 0.1)


# === M1-abl parity =================================================================================================


def _spy_smooth(model, monkeypatch):
    seen = []
    original = model.encoder.forward_smooth

    def spy(h, y_mask):
        out = original(h, y_mask)
        seen.append(tuple(v.detach().clone() for v in out))
        return out

    monkeypatch.setattr(model.encoder, "forward_smooth", spy)
    return seen


def test_m1_abl_diff_loss_is_r1spks_cfm_loss_with_mu_x_h(monkeypatch):
    _, model, _ = build_arm("round3_m1_abl")
    assert type(model.decoder).compute_loss is BASECFM.compute_loss
    smooth = _spy_smooth(model, monkeypatch)
    calls = []
    original = model.decoder.compute_loss

    def spy(x1, mask, mu, spks=None, cond=None):
        calls.append({"rng": torch.get_rng_state(), "x1": x1, "mask": mask, "mu": mu.detach().clone(), "spks": spks})
        return original(x1=x1, mask=mask, mu=mu, spks=spks, cond=cond)

    monkeypatch.setattr(model.decoder, "compute_loss", spy)
    model.train()
    torch.manual_seed(5)
    losses = model.get_losses(_train_batch())
    assert list(losses) == LOSS_KEYS["abl"]
    (call,) = calls
    ((x_g, xp, _, _),) = smooth
    assert torch.equal(call["mu"], xp) and not torch.equal(call["mu"], x_g)  # X_h, not the coarse mel X_g
    after = torch.get_rng_state()
    torch.set_rng_state(call["rng"])
    with torch.no_grad():
        want, _ = BASECFM.compute_loss(model.decoder, call["x1"], call["mask"], xp, spks=call["spks"])
    assert torch.equal(losses["diff_loss"].detach(), want)
    assert torch.equal(after, torch.get_rng_state())  # nothing else drew after it


def test_m1_abl_synthesis_is_cfm_forward_with_mu_x_h(monkeypatch):
    _, model, _ = build_arm("round3_m1_abl")
    model.eval()
    smooth = _spy_smooth(model, monkeypatch)
    calls = []
    original = model.decoder.forward

    def spy(mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, generator=None):
        calls.append({"mu": mu.clone(), "mask": mask.clone(), "spks": spks.clone()})
        return original(mu, mask, n_timesteps, temperature, spks, cond, generator=generator)

    monkeypatch.setattr(model.decoder, "forward", spy)
    out = _synth(model, batch_for("round1_spk"))
    (call,) = calls
    ((_, xp, _, _),) = smooth
    assert torch.equal(call["mu"], xp)
    gen = torch.Generator().manual_seed(item_seed(SAMPLING_SEED, "m1c-item"))
    want = CFM.forward(model.decoder, xp, call["mask"], 4, 0.667, call["spks"], generator=gen)
    assert torch.equal(out["decoder_outputs"], want[:, :, : out["decoder_outputs"].shape[-1]])


# === Routing and loss keys =========================================================================================


def _grads(model, loss) -> set:
    params = dict(model.named_parameters())
    grads = torch.autograd.grad(loss, list(params.values()), retain_graph=True, allow_unused=True)
    return {n for n, g in zip(params, grads, strict=True) if g is not None and g.any()}


@contextlib.contextmanager
def _mu_slot_spy(model):
    """Records what the decoder's estimator gets in its mu slot (its third argument), per call."""
    seen = []
    handle = model.decoder.estimator.register_forward_pre_hook(lambda m, args: seen.append(args[2].detach().clone()))
    try:
        yield seen
    finally:
        handle.remove()


def test_routing_m1(monkeypatch):
    _, model, _ = build_arm("round3_m1")
    model.train()
    smooth = _spy_smooth(model, monkeypatch)
    with _mu_slot_spy(model) as mu_slot:
        torch.manual_seed(5)
        losses, stats = model.get_losses_and_stats(_train_batch())
    assert list(losses) == LOSS_KEYS["sfm"] and set(stats) == STAT_KEYS["sfm"]
    assert len(mu_slot) == 1 and not mu_slot[0].any() and mu_slot[0].shape == smooth[0][1].shape  # zeros
    g = {k: _grads(model, v) for k, v in losses.items()}
    for k in ("t_loss", "sigma_loss", "mu_loss"):
        assert not any(n.startswith(("decoder.", "encoder.proj_mu.")) for n in g[k]), k
        assert any(n.startswith("encoder.proj_sfm.") for n in g[k]), k
        assert any(n.startswith("encoder.encoder.attn_layers.0.") for n in g[k]), k  # the phone-rate layers too
    assert not any(n.startswith(("decoder.", "encoder.proj_sfm.")) for n in g["coarse_loss"])
    assert "encoder.proj_mu.weight" in g["coarse_loss"]
    assert any(n.startswith("decoder.") for n in g["sfm_loss"]) and "encoder.proj_mu.weight" not in g["sfm_loss"]
    assert g["dur_loss"] and all(n.startswith("encoder.proj_w.") for n in g["dur_loss"])
    # X_h is not detached in x_t and u: the flow-matching loss reaches the head's X_h rows
    proj = dict(model.named_parameters())["encoder.proj_sfm.proj.weight"]
    (g_fm,) = torch.autograd.grad(losses["sfm_loss"], [proj], retain_graph=True)
    assert g_fm[2:].any() and not g_fm[:2].any()
    (g_t,) = torch.autograd.grad(losses["t_loss"] + losses["sigma_loss"], [proj], retain_graph=True)
    assert g_t[0].any() and g_t[1].any() and not g_t[2:].any()
    # synthesis: zeros in the mu slot at every step
    model.eval()
    with _mu_slot_spy(model) as mu_slot:
        _synth(model, batch_for("round1_spk"), alpha=2.5)
    assert len(mu_slot) == 4 and not any(m.any() for m in mu_slot)


def test_routing_m1_abl(monkeypatch):
    _, model, _ = build_arm("round3_m1_abl")
    model.train()
    smooth = _spy_smooth(model, monkeypatch)
    with _mu_slot_spy(model) as mu_slot:
        torch.manual_seed(5)
        losses = model.get_losses(_train_batch())
    assert len(mu_slot) == 1 and torch.equal(mu_slot[0], smooth[0][1])  # the head's X_h
    total = sum(losses.values())
    params = dict(model.named_parameters())
    gw, gb = torch.autograd.grad(total, [params["encoder.proj_sfm.proj.weight"], params["encoder.proj_sfm.proj.bias"]])
    assert not gw[:2].any() and not gb[:2].any()  # the t / log sigma2 rows: exactly zero
    assert gw[2:].any() and gb[2:].any()
    model.eval()
    smooth.clear()
    with _mu_slot_spy(model) as mu_slot:
        _synth(model, batch_for("round1_spk"))
    assert len(mu_slot) == 4 and all(torch.equal(m, smooth[0][1]) for m in mu_slot)


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_training_step_sums_and_logs_exactly_the_arms_keys(arm):
    from matcha.adapter import MatchaAdapter

    c, model, _ = build_arm(arm)
    model.train()
    torch.manual_seed(5)
    loss, logs = MatchaAdapter(c, speakers=speakers(c.model.n_spks)).training_step(model, _train_batch())
    mode = M1_ARMS[arm]
    assert set(logs) == set(LOSS_KEYS[mode]) | STAT_KEYS[mode]
    assert torch.equal(loss, sum(logs[k] for k in LOSS_KEYS[mode]))
    assert all(not logs[k].requires_grad for k in STAT_KEYS[mode])
    assert list(model.get_losses(_train_batch())) == LOSS_KEYS[mode]


# === Engine path ===================================================================================================

ENGINE_KEYS = {"step", "time", "elapsed", "epoch", "loss", "lr", "grad_norm/model"}


@pytest.fixture(scope="module")
def m1_exports(tmp_path_factory):
    """One tiny 2-step engine export per arm (``tests/test_backend.py``'s ``make_export``), built on first use."""
    from test_backend import N_SPK, make_export

    cache = {}

    def get(arm):
        if arm not in cache:
            cache[arm] = make_export(
                tmp_path_factory.mktemp(arm), "round1_spk", f"experiment={arm}", f"data.n_spks={N_SPK}"
            )
        return cache[arm]

    return get


def _mel(backend, item, sampling):
    (got,) = backend.synthesise([item], sampling)
    assert got.failure is None and got.mel.shape[0] == 80 and bool(torch.isfinite(torch.from_numpy(got.mel)).all())
    return got.mel


@needs_manifest
@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_m1_trains_through_the_engine_and_synthesises(m1_exports, arm):
    """2 engine steps (tiny dims, fp32) write an export whose config records the block and whose weights carry the
    heads, which moved from their init; the logged keys are exactly the engine's, the arm's losses and (M1) the sfm/*
    statistics; the backend synthesises at NFE 10 (M1 at alpha 1 and 2.5, passed explicitly, with per-item metadata;
    no alpha is refused). M1-abl passes ``check_backend`` here; M1's is
    ``test_m1_check_backend_passes_without_the_clamp`` and ``test_m1_clamped_head_is_seed_independent`` (THESIS
    ruling, research/35 §5.2)."""
    from accelerate.utils import set_seed

    from matcha.adapter import MatchaAdapter
    from matcha.backend import MatchaBackend
    from matcha.engine_config import MatchaRunConfig
    from ro_tts_infer.contracts import SamplingSpec, SynthItem
    from ro_tts_infer.export import read_export
    from ro_tts_infer.testing import TEXTS, check_backend

    mode = M1_ARMS[arm]
    path = m1_exports(arm)
    raw = torch.load(path, weights_only=True)
    assert raw["config"]["arm"] == arm and raw["config"]["model"]["sfm"]["mode"] == mode
    c = MatchaRunConfig.model_validate(raw["config"])
    with torch.random.fork_rng(devices=[]):
        set_seed(c.seed)  # as the engine builds
        init = MatchaAdapter(c, speakers=read_export(path).speaker_map).build_model().state_dict()
    trained = raw["model"]
    assert set(trained) == set(init) and {k for k in init if k.startswith(NEW)} == NEW_KEYS
    for k in ("encoder.proj_mu.weight", "encoder.proj_sfm.conv_1.weight", "encoder.proj_sfm.proj.weight"):
        assert not torch.equal(trained[k], init[k]), k
    rows = [json.loads(line) for line in (path.parents[1] / "metrics.jsonl").read_text().splitlines() if line]
    train = [r for r in rows if "loss" in r]
    assert len(train) == 2
    for r in train:
        assert set(r) == ENGINE_KEYS | set(LOSS_KEYS[mode]) | STAT_KEYS[mode], sorted(r)
        assert all(math.isfinite(r[k]) for k in LOSS_KEYS[mode])
        assert math.isclose(r["loss"], sum(r[k] for k in LOSS_KEYS[mode]), rel_tol=1e-5)

    sampling = SamplingSpec(seed=SAMPLING_SEED, nfe=10, temperature=0.667)
    code = sorted(read_export(path).speaker_ids)[1]
    item = SynthItem("rotts-0001", TEXTS[1], speaker=code)  # the package's conformance text
    if mode == "abl":
        summary = check_backend(MatchaBackend, path)
        assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
        with pytest.raises(ValueError, match="sfm_alpha"):
            MatchaBackend(sfm_alpha=2.5).load(path, device="cpu", dtype="float32")
        backend = _loaded(path)
        _mel(backend, item, sampling)
        assert backend.sfm_metadata == {}
        return
    missing = _loaded(path)  # no SamplingSpec.alpha in ro_tts_infer yet, and no sfm_alpha: refused, no default
    with pytest.raises(ValueError, match="needs its alpha"):
        _mel(missing, item, sampling)
    mels, metas = {}, {}
    for alpha in (1.0, 2.5):
        backend = _loaded(path, sfm_alpha=alpha)
        torch.manual_seed(99)
        before = torch.get_rng_state()
        mels[alpha] = _mel(backend, item, sampling)
        assert torch.equal(before, torch.get_rng_state())
        assert list(backend.sfm_metadata) == [("rotts-0001", SAMPLING_SEED, alpha)]
        meta = metas[alpha] = backend.sfm_metadata["rotts-0001", SAMPLING_SEED, alpha]
        assert set(meta) == {"t_hat", "sigma2_hat", "t_tilde", "delta", "noise_coef", "alpha"}
        assert meta["alpha"] == alpha
        assert all(math.isfinite(v) for v in meta.values())
        want = max(alpha * (math.sqrt(meta["sigma2_hat"]) + (1 - SIGMA_MIN) * meta["t_hat"]), 1.0)
        assert math.isclose(meta["delta"], want, rel_tol=1e-6)
        assert math.isclose(meta["t_tilde"], alpha * meta["t_hat"] / meta["delta"], rel_tol=1e-6)
    assert metas[1.0]["t_hat"] == metas[2.5]["t_hat"] and metas[1.0]["sigma2_hat"] == metas[2.5]["sigma2_hat"]
    if metas[1.0]["delta"] > 1:  # both clamp: alpha cancels (t~ = t / (sqrt(s2) + (1 - sigma_min) t), X_h~ likewise)
        assert math.isclose(metas[1.0]["t_tilde"], metas[2.5]["t_tilde"], rel_tol=1e-6)
    else:
        assert not (mels[1.0].shape == mels[2.5].shape and (mels[1.0] == mels[2.5]).all())


def _loaded(path: Path, **kwargs):
    """A ``MatchaBackend(**kwargs)`` with ``path`` loaded on the CPU in fp32."""
    from matcha.backend import MatchaBackend

    backend = MatchaBackend(**kwargs)
    backend.load(path, device="cpu", dtype="float32")
    return backend


def _sampling_with_alpha():
    """``SamplingSpec`` with an ``alpha`` field, as ro_tts_infer will carry it (the backend reads it if present)."""
    from ro_tts_infer.contracts import SamplingSpec

    class SamplingWithAlpha(SamplingSpec):
        alpha: float | None = None

    return SamplingWithAlpha


def _scaled_sum(meta: dict) -> float:
    """alpha (sqrt(sigma2_hat) + (1 - sigma_min) t_hat): Delta is its max with 1, so "Delta < 1" in the ruling means
    this value is below 1 (and the recorded Delta is exactly 1, no clamp)."""
    return meta["alpha"] * (math.sqrt(meta["sigma2_hat"]) + (1 - SIGMA_MIN) * meta["t_hat"])


def set_head(path: Path, out: Path, t_hat: float, sigma2_hat: float) -> Path:
    """A copy of the M1 export ``path`` whose head predicts the same t_hat and sigma2_hat for every item: rows 0 and 1
    of ``encoder.proj_sfm.proj`` get zero weights and the biases logit(t_hat) and log(sigma2_hat), so the frame means
    are those values (up to fp32 rounding). Every other tensor is unchanged."""
    raw = torch.load(path, weights_only=True)
    w, bias = raw["model"]["encoder.proj_sfm.proj.weight"], raw["model"]["encoder.proj_sfm.proj.bias"]
    w[:2] = 0.0
    bias[0], bias[1] = math.log(t_hat / (1 - t_hat)), math.log(sigma2_hat)
    torch.save(raw, out)
    return out


@needs_manifest
def test_m1_check_backend_passes_without_the_clamp(m1_exports, tmp_path):
    """THESIS ruling on the Delta clamp (research/35 §5.2), (i): an M1 export whose head gives Delta < 1 for every item
    (t_hat 0.2, sigma2_hat 0.01: 0.1 + 0.2 (1 - sigma_min) < 1 at alpha 1, so Delta = 1) passes ``check_backend`` in
    full, the seed dependence included, with alpha passed explicitly (``MatchaBackend(sfm_alpha=1.0)``)."""
    from matcha.backend import MatchaBackend
    from ro_tts_infer.testing import check_backend

    path = set_head(m1_exports("round3_m1"), tmp_path / "unclamped.pt", t_hat=0.2, sigma2_hat=0.01)
    made = []

    def factory():
        made.append(MatchaBackend(sfm_alpha=1.0))
        return made[-1]

    summary = check_backend(factory, path)
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
    (backend,) = made
    assert {seed for _, seed, _ in backend.sfm_metadata} == {7, 8}  # check_backend's seed and the other one
    for key, meta in backend.sfm_metadata.items():
        assert _scaled_sum(meta) < 1 and meta["delta"] == 1.0, (key, meta)  # no clamp on any item
        assert math.isclose(meta["t_hat"], 0.2, rel_tol=1e-5), (key, meta)
        assert math.isclose(meta["sigma2_hat"], 0.01, rel_tol=1e-5), (key, meta)


def _noise_coefficients(backend, monkeypatch) -> list:
    """Spy on the backend model's ``sfm_start``: per call, the start's noise coefficient sqrt(max((1 - (1 - sigma_min)
    t~)^2 - sigma2~, 0)), read as ``sfm_start`` itself computes it (X_h = 0, x0 = 1), one value per item."""
    seen, original = [], backend.model.decoder.sfm_start

    def spy(xp, tp, logsigma_p, x0, alpha):
        coef, _, _ = original(torch.zeros_like(xp), tp, logsigma_p, torch.ones_like(x0), alpha)
        seen.extend(coef[:, 0, 0].tolist())
        return original(xp, tp, logsigma_p, x0, alpha)

    monkeypatch.setattr(backend.model.decoder, "sfm_start", spy)
    return seen


@needs_manifest
def test_m1_clamped_head_is_seed_independent(m1_exports, tmp_path, monkeypatch):
    """THESIS ruling, (ii): with Delta > 1 for every item, the start's noise coefficient is 0 in exact arithmetic
    ((1 - (1 - sigma_min) t~) = sigma~ when Delta clamps), so the mel does not depend on the seed; the rest of
    ``check_backend`` holds (RNG untouched, order and batch independence, an unknown speaker refused).

    In fp32 the coefficient is the square root of a rounding residue that depends on each item's frame count (the
    head's frame means), so it lands at 0 or just above (dry run, 2026-12-07, heads t_hat 0.8 / sigma2_hat 0.25 and
    0.7 / 0.36 at alpha 1: per item 0, 1.7e-4 and 2.1e-4). Checked: every item clamps; every coefficient is below
    1e-3 (sqrt of a few fp32 ulps at 1); where it is exactly 0 the mel is bitwise the same for seeds 7 and 8 (at
    least one such item); where it is not, the seed reaches the mel only through that residue (reported, no
    tolerance). A deviation from "seed-independent" in fp32, reported to CONTRACT; upstream's maths is unchanged."""
    import numpy as np

    from matcha.backend import MatchaBackend
    from ro_tts_infer.contracts import SamplingSpec, SynthItem
    from ro_tts_infer.export import read_export
    from ro_tts_infer.testing import TEXTS

    exp = read_export(m1_exports("round3_m1"))
    code = sorted(exp.speaker_ids)[0]
    items = [SynthItem(f"t{k}", t, speaker_id=exp.speaker_row(code), speaker=code) for k, t in enumerate(TEXTS)]
    sampling = SamplingSpec(seed=7, nfe=4, temperature=1.0)  # check_backend's
    exact = 0
    for t_hat, sigma2_hat in ((0.8, 0.25), (0.7, 0.36)):
        path = set_head(m1_exports("round3_m1"), tmp_path / f"clamped-{t_hat}.pt", t_hat, sigma2_hat)
        backend = MatchaBackend(sfm_alpha=1.0)
        backend.load(path, device="cpu", dtype="float32")
        coefs = _noise_coefficients(backend, monkeypatch)
        torch.manual_seed(1234)
        before = torch.get_rng_state()
        a = {o.item_id: o.mel for o in backend.synthesise(items, sampling)}
        assert torch.equal(before, torch.get_rng_state())
        other = {o.item_id: o.mel for o in backend.synthesise(items, sampling.model_copy(update={"seed": 8}))}
        assert len(coefs) == 2 * len(items) and coefs[: len(items)] == coefs[len(items) :]  # per item, not per seed
        for item, coef in zip(items, coefs, strict=False):
            for seed in (7, 8):
                meta = backend.sfm_metadata[item.item_id, seed, 1.0]
                assert _scaled_sum(meta) > 1 and meta["delta"] > 1, (item.item_id, meta)
                assert meta["noise_coef"] == coef  # research/35 §5.3 (d): the record carries the coefficient
            assert 0 <= coef < 1e-3, coefs
            if coef == 0:
                exact += 1
                assert np.array_equal(a[item.item_id], other[item.item_id])  # seed-independent, bitwise
        b = {o.item_id: o.mel for o in backend.synthesise(list(reversed(items)), sampling)}
        alone = {o.item_id: o.mel for o in backend.synthesise(items[1:2], sampling)}
        assert all(np.array_equal(a[k], b[k]) for k in a) and np.array_equal(a["t1"], alone["t1"])
        bad = SynthItem("bad", TEXTS[0], speaker_id=exp.n_spks + 5, speaker="ZZZ")
        with pytest.raises((KeyError, ValueError, IndexError)):
            list(backend.synthesise([bad], sampling))
    assert exact >= 1


def clamp_seed_report(root: Path) -> dict:
    """``python tests/test_m1.py clamp-seed <dir>``: for the two clamped heads of the test above, per item the noise
    coefficient and the largest absolute difference between the seed-7 and seed-8 mels (informational)."""
    import numpy as np
    from test_backend import N_SPK, make_export

    from matcha.backend import MatchaBackend
    from ro_tts_infer.contracts import SamplingSpec, SynthItem
    from ro_tts_infer.export import read_export
    from ro_tts_infer.testing import TEXTS

    base = make_export(root, "round1_spk", "experiment=round3_m1", f"data.n_spks={N_SPK}")
    exp = read_export(base)
    code = sorted(exp.speaker_ids)[0]
    items = [SynthItem(f"t{k}", t, speaker_id=exp.speaker_row(code), speaker=code) for k, t in enumerate(TEXTS)]
    sampling = SamplingSpec(seed=7, nfe=4, temperature=1.0)
    report = {}
    for t_hat, sigma2_hat in ((0.8, 0.25), (0.7, 0.36)):
        backend = MatchaBackend(sfm_alpha=1.0)
        backend.load(set_head(base, root / f"clamped-{t_hat}.pt", t_hat, sigma2_hat), device="cpu", dtype="float32")
        with pytest.MonkeyPatch.context() as mp:
            coefs = _noise_coefficients(backend, mp)
            a = {o.item_id: o.mel for o in backend.synthesise(items, sampling)}
            b = {o.item_id: o.mel for o in backend.synthesise(items, sampling.model_copy(update={"seed": 8}))}
        report[f"t_hat {t_hat}, sigma2_hat {sigma2_hat}"] = {
            k: {"noise_coefficient": c, "max_abs_mel_diff_seed7_vs_8": float(np.abs(a[k] - b[k]).max())}
            for k, c in zip(a, coefs, strict=False)
        }
    return report


@needs_manifest
def test_m1_backend_alpha_sources_and_metadata(m1_exports, tmp_path):
    """alpha comes from ``SamplingSpec.alpha`` when present, else ``sfm_alpha``; neither is refused, both different
    too; a re-synthesis at another alpha (or seed) keeps both records (keys (item_id, seed, alpha)); a new ``load``
    clears them. alpha must be finite and >= 1 at every entry (NaN, inf, below 1 refused)."""
    from matcha.backend import MatchaBackend
    from ro_tts_infer.contracts import SamplingSpec, SynthItem
    from ro_tts_infer.export import read_export
    from ro_tts_infer.testing import TEXTS

    path = set_head(m1_exports("round3_m1"), tmp_path / "unclamped.pt", t_hat=0.2, sigma2_hat=0.01)
    code = sorted(read_export(path).speaker_ids)[0]
    item = SynthItem("rotts-0001", TEXTS[1], speaker=code)
    spec = _sampling_with_alpha()
    backend = _loaded(path)
    with pytest.raises(ValueError, match="needs its alpha"):
        _mel(backend, item, spec(seed=7, nfe=4, temperature=0.667))
    mels = {alpha: _mel(backend, item, spec(seed=7, nfe=4, temperature=0.667, alpha=alpha)) for alpha in (1.0, 2.5)}
    _mel(backend, item, spec(seed=8, nfe=4, temperature=0.667, alpha=1.0))
    assert set(backend.sfm_metadata) == {("rotts-0001", 7, 1.0), ("rotts-0001", 7, 2.5), ("rotts-0001", 8, 1.0)}
    meta = backend.sfm_metadata
    assert meta["rotts-0001", 7, 2.5]["alpha"] == 2.5
    assert _scaled_sum(meta["rotts-0001", 7, 1.0]) < _scaled_sum(meta["rotts-0001", 7, 2.5]) < 1  # 0.3 and 0.75
    assert meta["rotts-0001", 7, 1.0]["t_tilde"] < meta["rotts-0001", 7, 2.5]["t_tilde"]  # alpha t_hat, no clamp
    assert not (mels[1.0].shape == mels[2.5].shape and (mels[1.0] == mels[2.5]).all())
    for bad in (float("nan"), float("inf"), 0.5):
        with pytest.raises(ValueError, match="finite alpha >= 1"):
            _mel(backend, item, spec(seed=7, nfe=4, temperature=0.667, alpha=bad))
    pinned = _loaded(path, sfm_alpha=1.0)
    same = _mel(pinned, item, SamplingSpec(seed=7, nfe=4, temperature=0.667))
    assert same.shape == mels[1.0].shape and (same == mels[1.0]).all()
    with pytest.raises(ValueError, match="!= MatchaBackend"):
        _mel(pinned, item, spec(seed=7, nfe=4, temperature=0.667, alpha=2.5))
    pinned.load(path, device="cpu", dtype="float32")
    assert pinned.sfm_metadata == {}
    for bad in (float("nan"), float("inf"), float("-inf"), 0.5, True):
        with pytest.raises(ValueError, match="finite alpha >= 1"):
            MatchaBackend(sfm_alpha=bad)


# === Config ========================================================================================================


def _dump(c) -> dict:
    return c.model_dump(mode="json", by_alias=True)


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_config_m1_arm_is_r1spk_plus_the_block(arm):
    c = arm_cfg(arm)
    a, b = _dump(c), _dump(arm_cfg("round1_spk"))
    block = a["model"].pop("sfm")
    assert block == {
        "mode": M1_ARMS[arm], "smoothing_layers": 1, "head_filter_channels": 256, "head_kernel_size": 3,
        "head_p_dropout": 0.1,
    }  # fmt: skip
    assert {k for k in a if a[k] != b[k]} == {"arm", "round", "run_name", "run_label", "tags", "engine"}
    assert {k for k in a["engine"] if a["engine"][k] != b["engine"][k]} == {
        "run_dir",
        "run_uid",
        "experiment",
        "run_name",
    }
    assert c.round == "round3" and c.identity_config()["model"]["sfm"] == block


def test_m1_init_seed():
    expected = int.from_bytes(hashlib.sha256(b"ro-tts/m1/sfm/1").digest()[:8], "big") >> 1
    assert m1_init_seed(1) == expected and 0 <= expected < 2**63
    assert len({m1_init_seed(s) for s in (1, 2, 3)}) == 3 and m1_init_seed(1) != dp_stress_seed(1)


@pytest.mark.parametrize(
    ("arm", "overrides", "match"),
    [
        ("round1_spk", [f"+model.sfm={BLOCK}"], "takes no model.sfm"),
        ("round3_m1", ["~model.sfm"], "needs model.sfm"),
        ("round3_m1", ["model.sfm.mode=abl"], "mode=sfm"),
        ("round3_m1_abl", ["model.sfm.mode=sfm"], "mode=abl"),
        ("round3_m1", ["model.sfm.mode=coarse"], "'sfm' or 'abl'"),
        ("round3_m1", ["model.sfm.smoothing_layers=2"], "smoothing_layers"),
        ("round3_m1", ["model.sfm.head_filter_channels=2"], "head_filter_channels"),
        ("round3_m1", ["model.sfm.head_filter_channels=256.0"], "head_filter_channels"),
        ("round3_m1", ["model.sfm.head_kernel_size=4"], "odd"),
        ("round3_m1", ["model.sfm.head_p_dropout=1.0"], "head_p_dropout"),
        ("round3_m1", ["+model.sfm.seed=1"], "seed"),
        ("round3_m1", ["model.dp_stress={n: 4, dim: 64}", "data.stress_mode=factorised", LABELS], "dp_stress"),
        ("round3_m1", ["model.n_stress=4", "data.stress_mode=factorised", LABELS], r"n_stress > 0"),
        ("round3_m1", ["model.word_features.dim=768", WORD_DATA], r"word_features\.dim > 0"),
        ("round3_m1_abl", ["model.out_size=172"], "out_size"),
    ],
)  # fmt: skip
def test_config_refusals(arm, overrides, match):
    """Each refusal names its field or rule (M1 brief §3.3 and §4)."""
    with pytest.raises(ValidationError, match=match):
        arm_cfg(arm, *overrides)


def test_model_refusals():
    """The model refuses what the config refuses, and a build without the adapter's seed names it."""
    import hydra

    model_cfg = arm_cfg("round3_m1").model.model_dump(by_alias=True) | {"n_spks": 16}
    assert "seed" not in model_cfg["sfm"]
    with pytest.raises(InstantiationException, match="m1_init_seed") as refused:
        hydra.utils.instantiate(model_cfg)
    assert isinstance(refused.value.__cause__, ValueError)
    for bad, match in (({"mode": "coarse"}, "mode"), ({"smoothing_layers": 2}, "one smoothing layer")):
        cfg = model_cfg | {"sfm": model_cfg["sfm"] | {"seed": 1} | bad}
        with pytest.raises(InstantiationException, match=match):
            hydra.utils.instantiate(cfg)
    cfg = model_cfg | {"sfm": model_cfg["sfm"] | {"seed": 1}, "out_size": 172}
    with pytest.raises(InstantiationException, match="out_size"):
        hydra.utils.instantiate(cfg)
    with pytest.raises(ValueError, match="seed"):
        build_sfm_heads(-1, 256, 80, 256, 3, 0.1)
    _, model, _ = build_arm("round3_m1")
    b = _train_batch()
    with pytest.raises(ValueError, match="out_size"):
        model(b["x"], b["x_lengths"], b["y"], b["y_lengths"], spks=b["spks"], out_size=16)
    _, spk, _ = build_arm("round1_spk")  # get_losses_and_stats on another arm: its base losses and no statistics
    torch.manual_seed(5)
    losses, stats = spk.get_losses_and_stats(b)
    torch.manual_seed(5)
    base = super(type(spk), spk).get_losses(b)
    assert stats == {} and list(losses) == ["dur_loss", "prior_loss", "diff_loss"] == list(base)
    assert all(torch.equal(losses[k], base[k]) for k in losses)


# === Precision (kernel-numerics-verifier, CPU part) ================================================================


class Elementwise(torch.nn.Module):
    """A stub estimator of elementwise ops only (none on autocast's lists), so the island is all that autocast could
    change."""

    def forward(self, x, mask, mu, t, spks=None, cond=None):
        return (0.5 * x + torch.sin(t.reshape(-1, 1, 1)) + mu) * mask


def test_island_is_fp32_under_autocast():
    cfm = _cfm(Elementwise(), n_spks=1)
    x1, mask, xp, tp, ls, _ = m1a_inputs(3)
    low = [v.bfloat16() for v in (x1, xp, tp, ls)]
    torch.manual_seed(5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast_l, cast_s = cfm.compute_loss_sfm(low[0], mask, low[1], low[2], low[3])
    torch.manual_seed(5)
    plain_l, plain_s = cfm.compute_loss_sfm(*(v.float() for v in low[:1]), mask, *(v.float() for v in low[1:]))
    for k in plain_l | plain_s:
        a, b = (cast_l | cast_s)[k], (plain_l | plain_s)[k]
        assert a.dtype == b.dtype == torch.float32 and torch.equal(a, b), k
    enc = text_encoders(None)[0].eval()
    h = torch.randn(2, 256, 20)
    y_mask = torch.ones(2, 1, 20)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, _, tp_out, ls_out = enc.forward_smooth(h, y_mask)
    assert tp_out.dtype == ls_out.dtype == torch.float32


def _numerics() -> dict:
    """kernel-numerics-verifier, CPU form, diagnostic only: the losses and statistics of ``compute_loss_sfm`` from the
    same bfloat16 inputs as the target (the fp32 island as written), the reference (the island bypassed: every op in
    bfloat16) and the golden (every op in fp64). The noise and t are drawn in fp32 from the same seed in all three
    and cast (``_ops_in``), so only the arithmetic differs. Gate (declared before running): target_err <= 2 ref_err +
    floor, floor = fp32 rounding of the golden; valid only when ref_err / max(|golden|, floor) <= 10 %."""
    cfm = _cfm(Elementwise(), n_spks=1)
    x1, mask, xp, tp, ls, _ = m1a_inputs(3)
    low = [v.bfloat16() for v in (x1, xp, tp, ls)]
    results = {}
    for name, dtype in (("golden", torch.float64), ("target", None), ("reference", torch.bfloat16)):
        args = low if dtype is None else [v.to(dtype) for v in low]
        with contextlib.nullcontext() if dtype is None else _ops_in(dtype):
            torch.manual_seed(5)
            losses, stats = cfm.compute_loss_sfm(args[0], mask.to(args[0].dtype), args[1], args[2], args[3])
        results[name] = {k: v.double() for k, v in (losses | stats).items()}
        results[name + "_dtype"] = str(losses["sfm_loss"].dtype)
    rows = {"dtypes": {k: results[k + "_dtype"] for k in ("golden", "target", "reference")}}
    for k, gold in results["golden"].items():
        ref_err = float((results["reference"][k] - gold).abs().max())
        tgt_err = float((results["target"][k] - gold).abs().max())
        floor = float((gold.float().double() - gold).abs().max())
        threshold = 2 * ref_err + floor
        ref_rel = ref_err / max(float(gold.abs().max()), floor, 1e-300)
        rows[k] = {
            "golden": float(gold), "target_err": tgt_err, "reference_err": ref_err, "ref_rel": ref_rel,
            "threshold": threshold, "gate_valid": ref_rel <= 0.1,
            "verdict": ("PASS" if tgt_err <= threshold else "FAIL") if ref_rel <= 0.1 else "INCONCLUSIVE",
        }  # fmt: skip
    return rows


@contextlib.contextmanager
def _ops_in(dtype):
    """Bypass the island: ``.float()`` keeps each floating tensor's dtype; the draws are fp32 from the same generator,
    cast to ``dtype``; ``F.mse_loss`` is written out for bfloat16 (CPU's ``mse_loss`` has no bfloat16 kernel)."""
    import torch.nn.functional as F

    saved = torch.Tensor.float, torch.randn_like, torch.rand, F.mse_loss
    randn_like, rand, mse = saved[1], saved[2], saved[3]

    def manual_mse(a, b, reduction="mean"):
        d = (a - b) ** 2
        return {"none": d, "sum": d.sum(), "mean": d.mean()}[reduction]

    to_float = saved[0]
    torch.Tensor.float = lambda self: self if self.is_floating_point() else to_float(self)
    torch.randn_like = lambda x: randn_like(x, dtype=torch.float32).to(x.dtype)
    torch.rand = lambda *a, dtype=None, **k: rand(*a, dtype=torch.float32, **k).to(dtype or torch.float32)
    F.mse_loss = manual_mse if dtype == torch.bfloat16 else mse
    try:
        yield
    finally:
        torch.Tensor.float, torch.randn_like, torch.rand, F.mse_loss = saved


# === script modes ==================================================================================================

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "m1c":
        print(m1c_digest(sys.argv[2]))
    elif mode in ("m1a", "m1a-dry"):
        root = Path(sys.argv[2]) if len(sys.argv) > 2 else upstream_root()
        if root is None:
            sys.exit("no upstream dir: pass it or set M1_UPSTREAM_DIR")
        up = load_upstream(root)
        import torchdiffeq

        print(f"upstream {root} at {UPSTREAM_COMMIT}; torch {torch.__version__}; torchdiffeq {torchdiffeq.__version__}",
              file=sys.stderr)  # fmt: skip
        ours, theirs = m1a_ours(), m1a_theirs(up)
        for case in M1A_SHA256:
            if mode == "m1a":
                _compare(ours[case], theirs[case], case)
                print(f'    "{case}": "{_sha_tensors(ours[case])}",  # bitwise equal to upstream')
            else:
                d = _diffs(ours[case], theirs[case])
                print(json.dumps({"case": case, "bitwise": all(v == 0 for v in d.values()),
                                  "max_abs_diff": max(d.values()), "nonzero": {k: v for k, v in d.items() if v != 0},
                                  "sha256_ours": _sha_tensors(ours[case])}))  # fmt: skip
    elif mode == "m1a-info":
        print(json.dumps(m1a_info(), indent=1))
    elif mode == "m1c-batch":
        _, model, _ = build_arm("round3_m1")
        model.eval()
        x1, mask, xp, tp, ls, spks = m1a_inputs(3)
        x0 = 0.667 * torch.randn(xp.shape, generator=torch.Generator().manual_seed(71))
        with torch.inference_mode():
            start, t_start, _ = model.decoder.sfm_start(xp, tp, ls, x0, 2.5)
            batch = model.decoder.solve_euler_sfm(start, t_start, 10, mask, spks)
            one = model.decoder.solve_euler_sfm
            single = torch.cat([
                one(start[i : i + 1], t_start[i : i + 1], 10, mask[i : i + 1], spks[i : i + 1]) for i in range(3)
            ])  # fmt: skip
        d = ((batch - single) * mask).abs().amax(dim=(1, 2))
        print(
            json.dumps({"max_abs_diff_per_item": d.tolist(), "bitwise": bool(torch.equal(batch * mask, single * mask))})
        )
    elif mode == "clamp-seed":
        print(json.dumps(clamp_seed_report(Path(sys.argv[2])), indent=1))
    elif mode == "legacy-refusals":
        print(json.dumps(legacy_refusals()))
    elif mode == "numerics":
        print(json.dumps(_numerics(), indent=1))
    else:
        sys.exit(__doc__)
