"""M1 gates P0-P5 (part 1; docs/collab/contract/M1-brief.md §6: "One V100, fp16 + GradScaler, both arms: A0-A3
resume-bitwise (mid-epoch and epoch boundary)"): ADR 0013 A0-A3 for ``round3_m1`` and ``round3_m1_abl`` through the
engine (``python -m matcha.train_engine``), mirroring tests/test_engine_resume_d1.py. The same file is the CPU check and
the V100 gate.

CRITERIA (fixed before these tests were run):

- Data: as tests/test_engine_resume_d1.py, one real Round 1 validation row of each of 10 speakers, each a different
  sentence (10 rows, batch 2 -> 5 batches per epoch, validation every 5 steps on the same rows), ``data.n_spks=10``.
  No sidecar (M1 is R1-spk plus SFM).
- A/A, per arm: two uninterrupted 8-step runs match bit for bit in every logged value (the losses, M1's ``sfm/*``
  statistics included, grad norm, lr, AMP scale, validation losses) and in the final model, optimizer, scheduler,
  GradScaler, step, sampler, adapter and RNG state. Each arm logged its own schema on every training row (M1: the
  seven losses and the six ``sfm/*`` statistics; M1-abl: its four losses and no ``sfm/*`` key), every value finite.
  The heads trained as designed, against their init rebuilt from the run's config as the engine builds it
  (``set_seed(seed)`` then the adapter, so the heads are ``m1_init_seed(seed)``'s): every ``encoder.proj_mu.`` and
  ``encoder.proj_sfm.`` weight moved; under M1-abl the head's t_hat and log sigma2_hat rows (rows 0 and 1 of
  ``encoder.proj_sfm.proj``, weight and bias) did not move (zero gradient, Adam without weight decay), the mel rows did;
  under M1 rows 0 and 1 moved.
- Resume, per arm: runs stopped after step 3 (mid-epoch) and step 5 (epoch boundary, right after a validation), then
  resumed, match control A bit for bit in all of these. M1's training draws (x0, t) come from the global RNG, so the
  RNG restore is exercised every step; the heads' weights are named explicitly.

Device from the environment, as tests/test_engine_resume_d1.py: ``MATCHA_TEST_DEVICE=cuda`` is the V100 gate (fp16 AMP
+ GradScaler, deterministic, eager: ``compile=false`` is the fixed Matcha setting); the default ``cpu`` hides the GPUs
from the runs and trains fp32 (``engine.mixed_precision=no``). ``segments.json`` proves the device.
"""

import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
DEVICE = os.environ.get("MATCHA_TEST_DEVICE", "cpu")
pytestmark = [
    pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted"),
    pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU"),
]
assert DEVICE in ("cpu", "cuda"), DEVICE
ARMS = {"round3_m1": "sfm", "round3_m1_abl": "abl"}
STEPS = 8
SEED = 3
N_TRAIN_SPK = 10
VOLATILE = ("time", "elapsed")  # wall clock differs by design
TRAINING_STATE = ("model", "optimizer", "schedulers", "scaler", "step", "sampler", "adapter", "rng")
HEADS = ("encoder.proj_mu.", "encoder.proj_sfm.")
T_SIGMA_ROWS = ("encoder.proj_sfm.proj.weight", "encoder.proj_sfm.proj.bias")  # rows 0, 1: t_hat, log sigma2_hat
LOGGED = {  # tests/test_m1.py's LOSS_KEYS and STAT_KEYS
    "sfm": {"dur_loss", "prior_loss", "sfm_loss", "coarse_loss", "mu_loss", "t_loss", "sigma_loss"}
    | {"sfm/t_hat", "sfm/t_h", "sfm/sigma2_hat", "sfm/sigma2_h", "sfm/delta", "sfm/delta_gt_1"},
    "abl": {"dur_loss", "prior_loss", "diff_loss", "coarse_loss"},
}


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    by_spk = defaultdict(list)
    for line in VAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_spk[row["speaker"]].append(row)
    speakers = sorted(by_spk)
    assert len(speakers) > N_TRAIN_SPK
    d = tmp_path_factory.mktemp("m1_manifests")
    train, seen = [], set()  # one row of each of 10 speakers, each a different sentence (as the S5 and D1 tests)
    for s in speakers[1 : N_TRAIN_SPK + 1]:
        train.append(next(r for r in by_spk[s] if r["text"] not in seen))
        seen.add(train[-1]["text"])
    _write(d / "train.jsonl", train)
    return d


def _run(manifests, arm, root, *extra):
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    train = manifests / "train.jsonl"
    cmd = [
        sys.executable, "-m", "matcha.train_engine", f"experiment={arm}", f"seed={SEED}",
        f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}", f"data.n_spks={N_TRAIN_SPK}",
        "data.batch_size=2", "data.num_workers=2", "model.decoder.num_mid_blocks=1",
        f"engine.max_steps={STEPS}", "engine.save_every=4", "engine.log_every=1", "engine.validation_every=5",
        f"run_root={root}", "run_label=run", "compile=false", *hw, *extra,
    ]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    if DEVICE == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # a CPU run even where a GPU is visible
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    # research/30 CR3 (exit-codes pin): a stop_after_step stop exits 4 ("stopped"), a finished run 0
    stopped = any(o.startswith("engine.stop_after_step=") and o != "engine.stop_after_step=0" for o in extra)
    assert res.returncode == (4 if stopped else 0), res.stdout[-3000:] + res.stderr[-6000:]
    return res


def _dir(root):
    return root / "run" / f"seed-{SEED}"


def _rows(root):
    rows = [json.loads(line) for line in (_dir(root) / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows]


def _final(root, step=STEPS):
    ckpts = _dir(root) / "checkpoints"
    last = json.loads((ckpts / "manifest.json").read_text())["generations"][-1]
    assert last["step"] == step
    return torch.load(ckpts / last["file"], map_location="cpu", weights_only=True)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _status(root):
    return json.loads((_dir(root) / "status.json").read_text())["state"]


def _gpus_per_segment(root):
    return {s["n_gpus"] for s in json.loads((_dir(root) / "segments.json").read_text())}


def _init_state(root, final):
    """The model's initial state_dict, built from the run's resolved config as the engine builds it (``set_seed`` of
    the init seed, then the adapter), on the CPU, leaving this process's global CPU RNG as it was."""
    from accelerate.utils import set_seed

    from matcha.adapter import MatchaAdapter
    from matcha.engine_config import MatchaRunConfig
    from ro_tts_data.speakers import SpeakerMap

    c = MatchaRunConfig.model_validate(json.loads((_dir(root) / "config.json").read_text()))
    with torch.random.fork_rng(devices=[]):
        set_seed(c.engine_config().effective_init_seed)
        return MatchaAdapter(c, speakers=SpeakerMap.from_checkpoint(final)).build_model().state_dict()


@pytest.fixture(scope="module", params=list(ARMS))
def controls(request, manifests, tmp_path_factory):
    arm = request.param
    roots = [tmp_path_factory.mktemp(f"{arm}_control_{n}") for n in ("a", "b")]
    for r in roots:
        _run(manifests, arm, r)
    return arm, roots


def test_aa_controls_match_bitwise(controls):
    arm, (a, b) = controls
    mode = ARMS[arm]
    rows = _rows(a)
    train = [r for r in rows if "loss" in r]
    assert [r["step"] for r in train] == list(range(1, STEPS + 1))
    assert [r["step"] for r in rows if "val/loss" in r] == [5]
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    for k in TRAINING_STATE:
        assert _same(fa[k], fb[k]), k
    assert _status(a) == "finished" and _gpus_per_segment(a) == {int(DEVICE == "cuda")}
    if DEVICE == "cuda":
        assert fa["scaler"] is not None and fa["scaler"]["scale"] == rows[-1]["amp_scale"]
    else:
        assert fa["scaler"] is None
    cfg = json.loads((_dir(a) / "config.json").read_text())
    assert cfg["arm"] == arm and cfg["model"]["sfm"]["mode"] == mode
    assert len(fa["adapter"]["speaker_map"]["speakers"]) == N_TRAIN_SPK
    # each arm's own schema on every training row, every value finite
    for r in train:
        assert LOGGED[mode] <= set(r) and (mode == "sfm" or not any(k.startswith("sfm/") for k in r)), r
        assert all(isinstance(r[k], float) and math.isfinite(r[k]) for k in LOGGED[mode]), r
    # the heads trained from their m1_init_seed init; M1-abl's t_hat / log sigma2_hat rows did not (zero gradient)
    init, model = _init_state(a, fa), fa["model"]
    assert set(init) == set(model)
    heads = [k for k in model if k.startswith(HEADS) and k.endswith(".weight")]
    assert len(heads) == 4 and all(not torch.equal(model[k].cpu(), init[k]) for k in heads), heads
    for k in T_SIGMA_ROWS:
        rows_01, mel = model[k][:2].cpu(), model[k][2:].cpu()
        assert torch.equal(rows_01, init[k][:2]) == (mode == "abl"), k
        assert not torch.equal(mel, init[k][2:]), k


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    arm, (control, _) = controls
    _run(manifests, arm, tmp_path, f"engine.stop_after_step={stop_at}")
    assert _status(tmp_path) == "stopped" and max(r["step"] for r in _rows(tmp_path)) == stop_at
    _run(manifests, arm, tmp_path)
    assert _status(tmp_path) == "finished" and _gpus_per_segment(tmp_path) == {int(DEVICE == "cuda")}
    assert _rows(tmp_path) == _rows(control)
    ref, new = _final(control), _final(tmp_path)
    heads = [k for k in ref["model"] if k.startswith(HEADS)]
    assert heads
    for k in heads:  # the heads by name (also covered by the whole state_dict below)
        assert torch.equal(new["model"][k].cpu(), ref["model"][k].cpu()), k
    for k in TRAINING_STATE:
        assert _same(new[k], ref[k]), k
