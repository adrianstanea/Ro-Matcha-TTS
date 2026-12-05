"""Porting gate (ADR 0017 item 3, READINESS R3): the engine path must reproduce the verified Lightning path.

PRE-REGISTERED CRITERION (fixed in this file before the gate was first run; changing it needs a new
commit and a note in the report):

Setup, identical for both paths: the arm's Round config (Lightning ``matcha/train.py
experiment=lightning/<arm>`` vs engine ``matcha/train_engine.py experiment=<arm>``), seed 3, the
first 10 utterances of the frozen ``val.jsonl`` as the train manifest, batch size 2, two loader
workers, the full-size model, deterministic mode, 3 optimizer steps. Both paths load the same
initial weights (a state dict saved by this test) before the first step; both reseed every RNG
from (seed, step) before each step. Observation points are identical (tests/_gate_capture.py).

- CPU, fp32 (``trainer.precision=32`` / ``engine.mixed_precision=no``), arms round1, round1_marks
  and round2_s2: at each of the 3 steps the batch file paths are the same, and the total loss,
  every loss term, every parameter gradient after backward, every gradient seen by
  ``optimizer.step`` (after clipping) and every parameter after the step are **bitwise equal**
  (``torch.equal``). Tolerance: none.
- GPU (V100), fp16 AMP (``16-mixed`` / ``fp16``) with GradScaler, deterministic: the same checks,
  plus the same GradScaler scale at every step and the same steps skipped. **Bitwise.** If any
  value differs, the test fails; the exact cause must be found and reported before any tolerance
  is proposed (none is set here).

The GPU variant runs when CUDA is visible (``scripts/server/run_gpu.sh``); on CPU it is skipped.

Speaker arms (added with contract/exit-codes, research/26 §3.1): S2 (round2_s2) is R1-spk plus factorised stress
ids, so it now has the speaker embedding of round1_spk. The Lightning reference has no speaker arm config and the
engine passes the speaker map at instantiation (``TextMelDataModule(speaker_map=...)``), so the reference runs
``experiment=lightning/<the arm's stress setup>`` (round2_s2 for S2, round1 for round1_spk) with the speaker map
given through Hydra: ``data.n_spks`` = the map's speakers and ``+data.speaker_map`` = the map of the training
manifest (sorted unique speakers, ``ro_tts_data.speakers.SpeakerMap``), which the engine builds the same way;
``data.n_spks`` is set on the engine side too. Lightning's own speaker path (``spks`` from the batch through
``spk_emb``) is upstream Matcha, unchanged. The criterion is the same, bitwise. Here the manifest is the first 10
validation rows (3 speakers), so ``n_spks = 3``. The config check compares round2_s2 with ``lightning/round2_s2``
plus ``data.n_spks=16``.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")

ARMS = ("round1", "round1_marks", "round2_s2", "round1_spk")
SPEAKER_ARMS = ("round2_s2", "round1_spk")  # matcha.engine_config.SPEAKER_ARMS among the gate's arms
LIGHTNING = {"round1_spk": "round1"}  # the legacy Lightning experiment with the arm's stress setup
STEPS, SEED = 3, 3
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")),
]


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    d = tmp_path_factory.mktemp("manifests")
    rows = VAL.read_text(encoding="utf-8").splitlines()[:10]
    (d / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return d / "train.jsonl"


def _env():
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests"), os.environ.get("PYTHONPATH", "")])
    }
    env.pop("MLFLOW_TRACKING_URI", None)
    return env


def _run(cmd):
    res = subprocess.run(cmd, cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=3600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-6000:]


def _speakers(arm, manifest, lightning=False):
    """Speaker arms: ``data.n_spks`` = the training manifest's speakers, and for Lightning also its map."""
    if arm not in SPEAKER_ARMS:
        return []
    from ro_tts_data.speakers import SpeakerMap, manifest_speakers

    speakers = manifest_speakers(str(manifest))
    m = SpeakerMap.build(speakers, n_spks=len(set(speakers)), val_speakers=speakers)
    out = [f"data.n_spks={m.n_rows}"]
    if lightning:
        out.append("+data.speaker_map={" + ",".join(f"{s}:{i}" for s, i in m.index.items()) + "}")
    return out


def _init_state(arm, path, manifest):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("train_engine.yaml", overrides=[f"experiment={arm}", *_speakers(arm, manifest)])
    torch.manual_seed(12345)
    torch.save(instantiate(cfg.model).state_dict(), path)


def _lightning(arm, device, manifest, init, out, tmp):
    hw = ["trainer.accelerator=cpu", "trainer.precision=32"] if device == "cpu" else ["trainer.accelerator=gpu"]
    _run(
        [
            sys.executable, "matcha/train.py", f"experiment=lightning/{LIGHTNING.get(arm, arm)}", f"seed={SEED}",
            f"data.train_filelist_path={manifest}", f"data.valid_filelist_path={manifest}",
            "data.batch_size=2", "data.num_workers=2", f"trainer.max_steps={STEPS}", "trainer.devices=1", *hw,
            "callbacks.rich_progress_bar=null", f"resume_dir={tmp / 'lightning'}", f"paths.log_dir={tmp / 'logs'}",
            "+callbacks.gate._target_=_gate_capture.GateCallback",
            f"+callbacks.gate.out={out}", f"+callbacks.gate.init_state={init}", *_speakers(arm, manifest, True),
        ]
    )  # fmt: skip


def _engine(arm, device, manifest, init, out, tmp):
    hw = ["engine.mixed_precision=no"] if device == "cpu" else []
    _run(
        [
            sys.executable, "tests/_gate_capture.py", str(out), str(init), f"experiment={arm}", f"seed={SEED}",
            f"data.train_filelist_path={manifest}", f"data.valid_filelist_path={manifest}",
            "data.batch_size=2", "data.num_workers=2", f"engine.max_steps={STEPS}", f"run_root={tmp / 'engine'}", *hw,
            *_speakers(arm, manifest),
        ]
    )  # fmt: skip


def _diff(a: dict, b: dict) -> list[str]:
    """Names whose tensors aren't bitwise equal (or exist on one side only)."""
    return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or not torch.equal(a[k], b[k]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arm", ARMS)
def test_engine_reproduces_lightning(arm, device, manifest, tmp_path):
    init = tmp_path / "init.pt"
    _init_state(arm, init, manifest)
    _lightning(arm, device, manifest, init, tmp_path / "lightning.pt", tmp_path)
    _engine(arm, device, manifest, init, tmp_path / "engine.pt", tmp_path)
    ref = torch.load(tmp_path / "lightning.pt", weights_only=True)
    new = torch.load(tmp_path / "engine.pt", weights_only=True)

    print(f"[gate] {arm}/{device}: natural init identical: {not _diff(ref['natural_init'], new['natural_init'])}")
    assert len(ref["steps"]) == len(new["steps"]) == STEPS
    for i, (r, n) in enumerate(zip(ref["steps"], new["steps"], strict=True), start=1):
        assert r["filepaths"] == n["filepaths"], f"step {i}: different batch"
        assert ("spks" in r) == ("spks" in n) == (arm in SPEAKER_ARMS), f"step {i}: speaker ids on one side only"
        if "spks" in r:
            assert torch.equal(r["spks"], n["spks"]), f"step {i}: speaker ids {r['spks']} vs {n['spks']}"
        assert r["scale"] == n["scale"], f"step {i}: GradScaler scale {r['scale']} vs {n['scale']}"
        assert not _diff(r["losses"], n["losses"]), f"step {i}: losses {r['losses']} vs {n['losses']}"
        assert r["backward_grads"], f"step {i}: no gradients recorded"
        assert not _diff(r["backward_grads"], n["backward_grads"]), f"step {i}: backward grads differ"
        assert ("step_grads" in r) == ("step_grads" in n), f"step {i}: skipped by only one GradScaler"
        if "step_grads" in r:
            assert not _diff(r["step_grads"], n["step_grads"]), f"step {i}: clipped grads differ"
            assert not _diff(r["params_after"], n["params_after"]), f"step {i}: parameters after the step differ"
        print(f"[gate] {arm}/{device} step {i}: scale={r['scale']} loss={float(r['losses']['loss']):.6f} "
              f"stepped={'step_grads' in r} grads={len(r['backward_grads'])} bitwise-equal")  # fmt: skip


@pytest.mark.parametrize("arm", ("round1", "round1_marks", "round2_s2"))
def test_engine_config_matches_lightning_reference(arm):
    """The engine arm and its legacy Lightning reference resolve to the same data, model and optimizer (for S2, the
    reference with the speaker count the gate gives it: R1-spk's 16)."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    spk = ["data.n_spks=16"] if arm in SPEAKER_ARMS else []
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        new = compose("train_engine.yaml", overrides=[f"experiment={arm}"])
        ref = compose("train.yaml", overrides=[f"experiment=lightning/{arm}", *spk])
    assert new.data.n_spks == (16 if arm in SPEAKER_ARMS else 1)
    for key in ("data", "model"):
        assert OmegaConf.to_container(new[key], resolve=True) == OmegaConf.to_container(ref[key], resolve=True), key
    assert (new.seed, new.run_name, new.arm) == (ref.seed, ref.run_name, ref.experiment_arm)
    assert new.engine.max_steps == 500_000  # user decision 2026-12-03; the Lightning reference keeps 1.125M
    assert new.engine.clip_groups[""] == ref.trainer.gradient_clip_val
    assert ref.trainer.get("gradient_clip_algorithm", "norm") == "norm"
    assert new.engine.deterministic == ref.trainer.deterministic
    assert (new.engine.mixed_precision, ref.trainer.precision) == ("fp16", "16-mixed")
