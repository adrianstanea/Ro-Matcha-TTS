"""LEGACY reference: ADR 0013 resume checks for Matcha-TTS under Lightning on CPU (A0-A3, mid-epoch and epoch boundary).

10 utterances with batch size 2 give 5 batches per epoch. Validation runs every epoch (after step
5) and as a sanity check at start, so the test also proves validation can't move the training RNG.
Two uninterrupted A/A controls must match bit for bit; resumed runs must match them bit for bit in
every step's loss and in the final weights.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
STEPS = 8


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    d = tmp_path_factory.mktemp("manifests")
    rows = VAL.read_text(encoding="utf-8").splitlines()[:10]
    for name in ("train.jsonl", "val.jsonl"):
        (d / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    return d


def _run(manifests, run_dir, *extra, check=True, extra_env=None):
    cmd = [sys.executable, "matcha/train.py", "experiment=lightning/round2_s2", "seed=3",
           f"data.train_filelist_path={manifests / 'train.jsonl'}", f"data.valid_filelist_path={manifests / 'val.jsonl'}",
           "data.batch_size=2", "data.num_workers=2", f"trainer.max_steps={STEPS}", "trainer.accelerator=cpu",
           "trainer.devices=1", "trainer.precision=32", "trainer.check_val_every_n_epoch=1",
           "model.decoder.num_mid_blocks=1", "callbacks.resume.save_every_n_steps=4", "callbacks.rich_progress_bar=null",
           f"resume_dir={run_dir}", f"paths.log_dir={run_dir.parent / 'logs'}", *extra]
    env = os.environ | (extra_env or {})
    if not extra_env:
        env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    if check:
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-5000:]
    return res


def _losses(run_dir):
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k != "time"} for r in rows]  # wall-clock differs by design


def _final_weights(run_dir):
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    last = man["generations"][-1]
    assert last["step"] == STEPS
    return torch.load(run_dir / "checkpoints" / last["file"], weights_only=True)["state_dict"]


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def controls(manifests, tmp_path_factory):
    dirs = [tmp_path_factory.mktemp(n) / "run" for n in ("control_a", "control_b")]
    for d in dirs:
        _run(manifests, d)
    return dirs


def test_aa_controls_match_bitwise(controls):
    a, b = controls
    assert [r["step"] for r in _losses(a)] == list(range(1, STEPS + 1))
    assert _losses(a) == _losses(b)
    assert _same(_final_weights(a), _final_weights(b))
    assert json.loads((a / "status.json").read_text())["state"] == "finished"


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, f"+callbacks.resume.stop_after_step={stop_at}")
    assert json.loads((run_dir / "status.json").read_text())["state"] == "stopped"
    _run(manifests, run_dir)
    assert _losses(run_dir) == _losses(controls[0])
    assert _same(_final_weights(run_dir), _final_weights(controls[0]))


def test_resume_refuses_changed_identity(manifests, controls, tmp_path):
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "+callbacks.resume.stop_after_step=2")
    res = _run(manifests, run_dir, "data.batch_size=4", check=False)
    assert res.returncode != 0 and "run identity changed" in (res.stdout + res.stderr)


def test_mlflow_one_run_across_resume(manifests, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # file store for tests only
    uri = f"file://{tmp_path / 'mlruns'}"
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "+callbacks.resume.stop_after_step=3", extra_env={"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"})
    run_id = json.loads((run_dir / "run.json").read_text())["mlflow_run_id"]
    _run(manifests, run_dir, extra_env={"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"})
    assert json.loads((run_dir / "run.json").read_text())["mlflow_run_id"] == run_id
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    ckpt = torch.load(run_dir / "checkpoints" / man["generations"][-1]["file"], weights_only=True)
    assert ckpt["ro_tts"]["mlflow_run_id"] == run_id
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.tags["arm"] == "round2_s2"
    assert client.get_experiment(run.info.experiment_id).name == "round2-matcha"
    assert [m.step for m in client.get_metric_history(run_id, "train/loss")] == list(range(1, STEPS + 1))
    assert len(client.search_runs([run.info.experiment_id])) == 1
