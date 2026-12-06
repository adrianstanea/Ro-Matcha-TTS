"""ADR 0013 A0-A3 for Matcha-TTS through the shared engine (``python -m matcha.train_engine``).

10 utterances with batch size 2 give 5 batches per epoch; validation runs every 5 steps, so it sits
on the epoch boundary and must not move the training RNG. Two uninterrupted A/A controls must match
bit for bit; runs stopped mid-epoch (step 3) and at the epoch boundary (step 5) and then resumed must
match them bit for bit in every logged value (losses, grad norm, lr, AMP scale, validation losses)
and in the final weights, optimizer and GradScaler state.

Device and compile come from the environment, so the same file is the GPU gate:
``MATCHA_TEST_DEVICE=cuda`` (fp16 AMP + GradScaler, deterministic) and ``MATCHA_TEST_COMPILE=1``.

The S2 arm trains on A4′ labels (research/26 A4 and A15): a synthetic sidecar (``ro_tts_frontend.testing``) labels
the 10 utterances, and every round2_s2 run names it. Its RoLEX covers only the words of the first 5, so the others'
new words are OOV and train on the unknown stress id 3 (the 4-row stress table's last row moves from zero).

S2 is R1-spk plus stress ids (research/26 §3.1; changed with contract/exit-codes, these runs were single-speaker
before): the 10 utterances hold 3 speakers, so every round2_s2 run sets ``data.n_spks=3``. An S2 adaptation from the
S2 control run (its final export, which records the labeller) on 4 utterances of a further speaker (``adapt.jsonl``,
labelled by the same sidecar) must start from the base's weights with the mean speaker row appended, condition every
adaptation utterance on that row, and export the base's map plus the adaptation speaker.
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
DEVICE = os.environ.get("MATCHA_TEST_DEVICE", "cpu")
COMPILE = os.environ.get("MATCHA_TEST_COMPILE") == "1"
pytestmark = [
    pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted"),
    pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU"),
]
STEPS = 8
N_SPK = 3  # speakers of the first 10 validation rows (bea, cau, dcs); asserted by the manifest fixture
VOLATILE = ("time", "elapsed")  # wall clock differs by design


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    d = tmp_path_factory.mktemp("manifests")
    lines = [line for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = lines[:10]
    train_speakers = {json.loads(r)["speaker"] for r in rows}
    assert len(train_speakers) == N_SPK
    other = next(json.loads(r)["speaker"] for r in lines if json.loads(r)["speaker"] not in train_speakers)
    adapt = [r for r in lines if json.loads(r)["speaker"] == other][:4]  # one speaker outside the base map
    (d / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (d / "adapt.jsonl").write_text("\n".join(adapt) + "\n", encoding="utf-8")
    from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar

    parsed = [json.loads(r) for r in rows + adapt]
    # RoLEX of the first 5 rows only: words new in the others are OOV -> stress id 3 (A15 b) in the runs below
    write_test_sidecar(parsed, d / "stress_labels.jsonl", first_vowel_rolex([r["text"] for r in parsed[:5]], d / "rolex"))
    from ro_tts_frontend.stress_labels import read_stress_sidecar

    assert any(w.reason == "oov" for r in read_stress_sidecar(d / "stress_labels.jsonl")[1] for w in r.words)
    return d / "train.jsonl"


def _labels(manifest):
    """The S2 sidecar override (research/26 A4) for the manifest's synthetic sidecar."""
    import hashlib

    path = manifest.parent / "stress_labels.jsonl"
    return f"data.stress_labels={{sidecar:'{path}',sha256:'{hashlib.sha256(path.read_bytes()).hexdigest()}'}}"


def _run(manifest, root, *extra, check=True, env=None, experiment="round2_s2", steps=STEPS, val_every=5, valid=None):
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    cmd = [
        sys.executable, "-m", "matcha.train_engine", f"experiment={experiment}", "seed=3",
        f"data.train_filelist_path={manifest}", f"data.valid_filelist_path={valid or manifest}",
        "data.batch_size=2", "data.num_workers=2", "model.decoder.num_mid_blocks=1",
        f"engine.max_steps={steps}", "engine.save_every=4", "engine.log_every=1",
        f"engine.validation_every={val_every}",
        f"run_root={root}", "run_label=run", f"compile={str(COMPILE).lower()}", *hw,
        *([_labels(manifest), f"data.n_spks={N_SPK}"] if experiment == "round2_s2" else []), *extra,
    ]  # fmt: skip
    full_env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    full_env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(cmd, cwd=ROOT, env=full_env | (env or {}), capture_output=True, text=True, timeout=3600)
    if check:
        # research/30 CR3 (exit-codes pin): a stop_after_step stop exits 4 ("stopped"), a finished run 0
        stopped = any(o.startswith("engine.stop_after_step=") and o != "engine.stop_after_step=0" for o in extra)
        assert res.returncode == (4 if stopped else 0), res.stdout[-3000:] + res.stderr[-6000:]
    return res


def _dir(root):
    return root / "run" / "seed-3"


def _rows(root):
    rows = [json.loads(line) for line in (_dir(root) / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows]


def _final(root, step=STEPS):
    ckpts = _dir(root) / "checkpoints"
    last = json.loads((ckpts / "manifest.json").read_text())["generations"][-1]
    assert last["step"] == step
    return torch.load(ckpts / last["file"], weights_only=True)


def _same(a, b):
    """Recursive bitwise equality of nested checkpoint state (tensors, dicts, lists, scalars)."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())  # GPU checkpoints hold CUDA tensors
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _status(root):
    return json.loads((_dir(root) / "status.json").read_text())["state"]


TRAINING_STATE = ("model", "optimizer", "schedulers", "scaler", "step", "sampler")


@pytest.fixture(scope="module")
def controls(manifest, tmp_path_factory):
    roots = [tmp_path_factory.mktemp(n) for n in ("control_a", "control_b")]
    for r in roots:
        _run(manifest, r)
    return roots


def test_aa_controls_match_bitwise(controls):
    a, b = controls
    rows = _rows(a)
    train = [r["step"] for r in rows if "loss" in r]
    assert train == list(range(1, STEPS + 1))
    assert [r["step"] for r in rows if "val/loss" in r] == [5]
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    assert all(_same(fa[k], fb[k]) for k in TRAINING_STATE)
    assert _status(a) == "finished"
    (table,) = [v for k, v in fa["model"].items() if k.endswith("stress_emb.weight")]  # zero-init, 4 rows (A15 b)
    assert table.shape[0] == 4 and table[3].abs().sum() > 0  # the unknown id was trained on, without an error
    if DEVICE == "cuda":  # A1 for the fp16 path: the GradScaler state is part of the checkpoint
        assert fa["scaler"] is not None and fa["scaler"]["scale"] == rows[-1]["amp_scale"]
    else:
        assert fa["scaler"] is None


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifest, controls, tmp_path, stop_at):
    _run(manifest, tmp_path, f"engine.stop_after_step={stop_at}")
    assert _status(tmp_path) == "stopped"
    assert max(r["step"] for r in _rows(tmp_path)) == stop_at
    _run(manifest, tmp_path)
    assert _status(tmp_path) == "finished"
    assert _rows(tmp_path) == _rows(controls[0])
    ref, new = _final(controls[0]), _final(tmp_path)
    assert all(_same(ref[k], new[k]) for k in TRAINING_STATE)


def test_resume_refuses_changed_identity(manifest, tmp_path):
    _run(manifest, tmp_path, "engine.stop_after_step=2")
    res = _run(manifest, tmp_path, "model.optimizer.lr=2e-4", check=False)
    assert res.returncode != 0 and "run identity changed" in (res.stdout + res.stderr)


def test_config_refuses_unknown_and_inconsistent_keys(manifest, tmp_path):
    res = _run(manifest, tmp_path, "+trainer.gradient_clip_val=1.0", check=False)
    assert res.returncode != 0 and "Extra inputs are not permitted" in res.stderr
    res = _run(manifest, tmp_path, "model.n_stress=0", check=False)  # round2_s2 is factorised
    assert res.returncode != 0 and "doesn't match data.stress_mode" in res.stderr
    assert not (_dir(tmp_path) / "checkpoints").exists()


def test_mlflow_one_run_across_resume(manifest, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # file store for tests only (client side)
    uri = f"file://{tmp_path / 'mlruns'}"
    env = {"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"}
    _run(manifest, tmp_path, "engine.stop_after_step=3", env=env)
    run_id = json.loads((_dir(tmp_path) / "run.json").read_text())["mlflow_run_id"]
    _run(manifest, tmp_path, env=env)
    assert _final(tmp_path)["identity"]["mlflow_run_id"] == run_id
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["arm"] == "round2_s2" and run.data.tags["trainer"] == "ro_tts_train.engine"
    assert run.data.tags["tags"] == "swara1,round2,s2,spk"  # S2 is a speaker arm (research/26 §3.1)
    assert run.data.params["data.n_spks"] == str(N_SPK) and run.data.params["model.n_spks"] == str(N_SPK)
    assert run.data.params["model.n_stress"] == "4" and run.data.params["engine.clip_groups."] == "5.0"
    assert client.get_experiment(run.info.experiment_id).name == "round2-matcha"
    assert [m.step for m in client.get_metric_history(run_id, "train/loss")] == list(range(1, STEPS + 1))
    assert len(client.search_runs([run.info.experiment_id])) == 1
    artifacts = {a.path for a in client.list_artifacts(run_id, "config")}
    assert {"config/engine.json", "config/identity.json"} <= artifacts


def test_adaptation_starts_from_base_weights(manifest, tmp_path):
    """R7: weights only from the base run dir, fresh optimizer, exports kept at fixed steps."""
    base = tmp_path / "base"
    _run(manifest, base, experiment="round1")
    adapt = tmp_path / "adapt"
    extra = ["adapt=bas_10", f"engine.init_from={_dir(base)}", "engine.export_steps=[2,4]"]
    _run(manifest, adapt, *extra, experiment="round1", steps=4, val_every=2)
    final = _final(adapt, 4)
    # Adam restarted at 0, not at the base's 8 (a GradScaler-skipped fp16 step doesn't count)
    assert 1 <= final["optimizer"]["state"][0]["step"].item() <= 4
    exports = sorted((_dir(adapt) / "exports").glob("step-*.pt"))
    assert [p.name for p in exports] == ["step-000000002.pt", "step-000000004.pt"]
    assert _same(torch.load(exports[-1], weights_only=True)["model"], final["model"])
    # a base from another arm (n_stress) is refused, and so is an unfinished base run
    stopped = tmp_path / "stopped"
    _run(manifest, stopped, "engine.stop_after_step=2", experiment="round1")
    res = _run(manifest, tmp_path / "early", "adapt=bas_10", f"engine.init_from={_dir(stopped)}", experiment="round1",
               steps=4, val_every=2, check=False)  # fmt: skip
    assert res.returncode != 0 and "is stopped, not finished" in res.stderr
    # an S2 adaptation (a speaker arm, research/26 §3.1) refuses this single-speaker base before reading any data;
    # the n_stress (stress_emb) refusal of check_init is tested in tests/test_engine_contract.py
    res = _run(manifest, tmp_path / "bad", *extra, experiment="round2_s2", steps=4, val_every=2, check=False)
    assert res.returncode != 0 and "has no speaker map" in res.stderr


def test_s2_adaptation_from_an_s2_base_uses_the_mean_row(manifest, controls, tmp_path):
    """research/26 §3.1: an S2 adaptation is an R1-spk adaptation (the base's map, the mean row) on A4′ labels."""
    from hydra import compose, initialize_config_dir
    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import base_state, build_datamodule, load_config, speaker_map

    adapt_rows = manifest.parent / "adapt.jsonl"
    extra = ["adapt=bas_10", f"engine.init_from={_dir(controls[0])}", "engine.export_steps=[2]"]
    adapt = tmp_path / "adapt"
    _run(adapt_rows, adapt, *extra, "data.batch_size=4", valid=manifest, steps=3, val_every=2)
    assert _status(adapt) == "finished"
    base = _final(controls[0])
    export = torch.load(_dir(adapt) / "exports" / "step-000000002.pt", weights_only=True)
    assert export["speaker_map"]["speakers"] == base["adapter"]["speaker_map"]["speakers"]
    adapt_spk = export["speaker_map"]["adapt_speaker"]
    assert adapt_spk is not None and export["speaker_ids"][adapt_spk] == N_SPK and export["n_spks"] == N_SPK + 1
    assert export["model"]["spk_emb.weight"].shape == (N_SPK + 1, 64)
    assert export["frontend"]["stress_mode"] == "factorised" and "stress_labeller" in export["frontend"]
    # step 0: what the adapter builds from the base, before any optimizer step
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(
            compose(
                "train_engine.yaml",
                overrides=["experiment=round2_s2", *extra[:2], f"data.n_spks={N_SPK}", "model.decoder.num_mid_blocks=1",
                           f"data.train_filelist_path={adapt_rows}", f"data.valid_filelist_path={manifest}",
                           _labels(manifest), "data.num_workers=0"],
            )
        )  # fmt: skip
    speakers = speaker_map(cfg)
    assert speakers.n_rows == N_SPK + 1 and speakers.adapt_speaker == adapt_spk
    model = MatchaAdapter(cfg, speakers=speakers).build_model()
    MatchaAdapter(cfg, speakers=speakers).init_weights(model, base_state(cfg))  # the engine's init_from hook
    got = {k: v.cpu() for k, v in model.state_dict().items()}
    want = {k: v.cpu() for k, v in base["model"].items()}
    rows, base_rows = got.pop("spk_emb.weight"), want.pop("spk_emb.weight")
    assert torch.equal(rows[:N_SPK], base_rows) and torch.equal(rows[N_SPK], base_rows.mean(0))  # the mean row
    assert _same(got, want)  # every other tensor, the stress table included
    # The run itself started from the base (audit nit N5, as in Grad-TTS; the checks above call init_weights
    # directly). Two Adam steps at lr 1e-4 move a weight by about 2e-4, so the step-2 export stays within 1e-2 of
    # the base everywhere, while a random init is further than that from it: a run that skipped init_from fails here.
    trained = {k: v.cpu() for k, v in export["model"].items()}
    assert trained.keys() == got.keys() | {"spk_emb.weight"}
    drift = {k: (trained[k].float() - got[k].float()).abs().max().item() for k in got if got[k].is_floating_point()}
    assert max(drift.values()) < 1e-2, max(drift.items(), key=lambda kv: kv[1])
    fresh = MatchaAdapter(cfg, speakers=speakers).build_model().state_dict()
    assert max((fresh[k].float() - got[k].float()).abs().max().item() for k in drift) > 1e-2
    ds = build_datamodule(cfg, speakers).trainset
    assert {ds[i]["spk"] for i in range(len(ds))} == {N_SPK}  # every adaptation utterance gets the mean row


def test_init_weights_are_the_base_checkpoint(manifest, tmp_path):
    from hydra import compose, initialize_config_dir
    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import base_state, load_config

    base = tmp_path / "base"
    _run(manifest, base, experiment="round1")
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(
            compose(
                "train_engine.yaml",
                overrides=["experiment=round1", "adapt=bas_10", f"engine.init_from={_dir(base)}",
                           "model.decoder.num_mid_blocks=1"],
            )
        )  # fmt: skip
    adapter = MatchaAdapter(cfg)
    model = adapter.build_model()
    adapter.init_weights(model, base_state(cfg))  # the engine's init_from hook (M0-M1)
    assert _same(model.state_dict(), _final(base)["model"])
