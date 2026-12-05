"""S5c pre-registered gate: ADR 0013 A/A and resume for the R1-spk arm through the engine
(``python -m matcha.train_engine experiment=round1_spk``), plus the speaker-map refusals, the mean-row
adaptation and an overfit check.

CRITERIA (fixed before the speaker code was run):

- Data: real Round 1 validation rows. The base trains on the first row of each of 10 speakers
  (10 rows, batch 2 -> 5 batches per epoch, validation every 5 steps on the same rows), so
  n_spks = 10 here. A further speaker, absent from that map, provides the adaptation set (4 rows).
- A/A: two uninterrupted 8-step runs match bit for bit in every logged value (losses, grad norm, lr,
  AMP scale, validation losses) and in the final model, optimizer, scheduler, GradScaler, step and
  sampler state. Resume: runs stopped after step 3 (mid-epoch) and step 5 (epoch boundary, right after
  a validation), then resumed, match control A in all of these, bit for bit, and in the adapter state
  (the speaker map).
- Refusals before training: a validation speaker absent from the map; ``data.n_spks`` different from
  the map length. On resume: a changed map (the same speakers relabelled) is refused as a changed run
  identity.
- Mean-row adaptation from the finished base run: rows 0-9 of the adapter's model at step 0 equal the
  base's bit for bit and row 10 is their mean; every adaptation item carries id 10; the export records
  the map with the adaptation speaker. A base from another arm is refused in both directions.
- Overfit: on 4 utterances (one batch of 4, 60 steps), the mean total loss and the mean prior loss of
  the last 5 steps are below those of the first 5.

Device from the environment, as tests/test_engine_resume.py: ``MATCHA_TEST_DEVICE=cuda`` is the V100
gate (fp16 AMP + GradScaler, deterministic, eager: ``compile=false`` is the fixed Matcha setting).
"""

import json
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
STEPS = 8
N_TRAIN_SPK = 10
VOLATILE = ("time", "elapsed")
TRAINING_STATE = ("model", "optimizer", "schedulers", "scaler", "step", "sampler", "adapter")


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
    assert len(speakers) > N_TRAIN_SPK + 1 and len(by_spk[speakers[0]]) >= 4
    d = tmp_path_factory.mktemp("manifests")
    train = [by_spk[s][0] for s in speakers[1 : N_TRAIN_SPK + 1]]
    _write(d / "train.jsonl", train)
    _write(d / "adapt.jsonl", by_spk[speakers[0]][:4])  # one speaker outside the base map
    _write(d / "overfit.jsonl", train[:4])
    _write(d / "val_unknown.jsonl", [*train, by_spk[speakers[-1]][0]])  # speakers[-1] is not trained on
    _write(d / "relabelled.jsonl", [(r | {"speaker": "zz" + r["speaker"]}) if r is train[0] else r for r in train])
    return d


def _run(train, root, *extra, valid=None, n_spks=N_TRAIN_SPK, experiment="round1_spk", steps=STEPS, val_every=5,
         check=True):  # fmt: skip
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    cmd = [
        sys.executable, "-m", "matcha.train_engine", f"experiment={experiment}", "seed=3",
        f"data.train_filelist_path={train}", f"data.valid_filelist_path={valid or train}", f"data.n_spks={n_spks}",
        "data.batch_size=2", "data.num_workers=2", "model.decoder.num_mid_blocks=1",
        f"engine.max_steps={steps}", "engine.save_every=4", "engine.log_every=1",
        f"engine.validation_every={val_every}", f"run_root={root}", "run_label=run", "compile=false", *hw, *extra,
    ]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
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
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _status(root):
    return json.loads((_dir(root) / "status.json").read_text())["state"]


@pytest.fixture(scope="module")
def controls(manifests, tmp_path_factory):
    roots = [tmp_path_factory.mktemp(n) for n in ("spk_control_a", "spk_control_b")]
    for r in roots:
        _run(manifests / "train.jsonl", r)
    return roots


def test_aa_controls_match_bitwise(controls):
    a, b = controls
    rows = _rows(a)
    assert [r["step"] for r in rows if "loss" in r] == list(range(1, STEPS + 1))
    assert [r["step"] for r in rows if "val/loss" in r] == [5]
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    assert all(_same(fa[k], fb[k]) for k in TRAINING_STATE)
    assert fa["model"]["spk_emb.weight"].shape == (N_TRAIN_SPK, 64)
    assert len(fa["adapter"]["speaker_map"]["speakers"]) == N_TRAIN_SPK
    assert _status(a) == "finished"
    if DEVICE == "cuda":
        assert fa["scaler"] is not None and fa["scaler"]["scale"] == rows[-1]["amp_scale"]


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    _run(manifests / "train.jsonl", tmp_path, f"engine.stop_after_step={stop_at}")
    assert _status(tmp_path) == "stopped" and max(r["step"] for r in _rows(tmp_path)) == stop_at
    _run(manifests / "train.jsonl", tmp_path)
    assert _status(tmp_path) == "finished"
    assert _rows(tmp_path) == _rows(controls[0])
    ref, new = _final(controls[0]), _final(tmp_path)
    assert all(_same(ref[k], new[k]) for k in TRAINING_STATE)


def test_unknown_validation_speaker_and_wrong_n_spks_are_refused(manifests, tmp_path):
    train = manifests / "train.jsonl"
    res = _run(train, tmp_path / "a", valid=manifests / "val_unknown.jsonl", check=False)
    assert res.returncode != 0 and "not in the speaker map" in res.stderr
    res = _run(train, tmp_path / "b", n_spks=N_TRAIN_SPK + 1, check=False)
    assert res.returncode != 0 and "n_spks" in res.stderr
    assert not (_dir(tmp_path / "a") / "checkpoints").exists() and not (_dir(tmp_path / "b") / "checkpoints").exists()


def test_resume_refuses_a_changed_map(manifests, tmp_path):
    _run(manifests / "train.jsonl", tmp_path, "engine.stop_after_step=2")
    res = _run(manifests / "relabelled.jsonl", tmp_path, check=False)
    out = res.stdout + res.stderr
    assert res.returncode != 0 and "run identity changed" in out and "config_sha256" in out


def test_mean_row_adaptation(manifests, controls, tmp_path):
    base_rows = _final(controls[0])["model"]["spk_emb.weight"]
    extra = ["adapt=bas_10", f"engine.init_from={_dir(controls[0])}", "engine.export_steps=[2]"]
    adapt = tmp_path / "adapt"
    _run(manifests / "adapt.jsonl", adapt, *extra, "data.batch_size=4", valid=manifests / "train.jsonl",
         steps=3, val_every=2)  # fmt: skip
    assert _status(adapt) == "finished"
    export = torch.load(_dir(adapt) / "exports" / "step-000000002.pt", weights_only=True)
    assert export["speaker_map"]["adapt_speaker"] is not None
    assert export["model"]["spk_emb.weight"].shape == (N_TRAIN_SPK + 1, 64)
    # step 0: what the adapter builds from the base, before any optimizer step
    from hydra import compose, initialize_config_dir
    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import base_state, build_datamodule, load_config, speaker_map

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(
            compose(
                "train_engine.yaml",
                overrides=[
                    "experiment=round1_spk", *extra[:2], f"data.n_spks={N_TRAIN_SPK}", "model.decoder.num_mid_blocks=1",
                    f"data.train_filelist_path={manifests / 'adapt.jsonl'}",
                    f"data.valid_filelist_path={manifests / 'train.jsonl'}",
                ],
            )
        )  # fmt: skip
    speakers = speaker_map(cfg)
    assert speakers.n_rows == N_TRAIN_SPK + 1
    adapter = MatchaAdapter(cfg, speakers=speakers)
    model = adapter.build_model()
    adapter.init_weights(model, base_state(cfg))  # the engine's init_from hook (M0-M1)
    rows = model.state_dict()["spk_emb.weight"]
    assert torch.equal(rows[:N_TRAIN_SPK], base_rows.cpu()) and torch.equal(rows[N_TRAIN_SPK], base_rows.cpu().mean(0))
    # every adaptation item is conditioned on the appended row
    ds = build_datamodule(cfg, speakers).trainset
    assert {ds[i]["spk"] for i in range(len(ds))} == {N_TRAIN_SPK}
    # a base from another arm is refused, in both directions
    res = _run(manifests / "adapt.jsonl", tmp_path / "wrong", *extra, experiment="round1", n_spks=1,
               valid=manifests / "train.jsonl", steps=3, val_every=2, check=False)  # fmt: skip
    assert res.returncode != 0 and "speaker map" in res.stderr
    plain = tmp_path / "plain.pt"
    torch.save({"model": {k: v for k, v in _final(controls[0])["model"].items() if k != "spk_emb.weight"}}, plain)
    res = _run(manifests / "adapt.jsonl", tmp_path / "wrong2", "adapt=bas_10", f"engine.init_from={plain}",
               valid=manifests / "train.jsonl", steps=3, val_every=2, check=False)  # fmt: skip
    assert res.returncode != 0 and "no speaker map" in res.stderr


def test_overfit_four_utterances(manifests, tmp_path):
    _run(manifests / "overfit.jsonl", tmp_path, "data.batch_size=4", "engine.save_every=1000", n_spks=4,
         steps=60, val_every=1000)  # fmt: skip
    rows = [r for r in _rows(tmp_path) if "loss" in r]
    assert len(rows) == 60 and all(torch.isfinite(torch.tensor(r["loss"])) for r in rows)

    def mean(key, part):
        return sum(r[key] for r in part) / len(part)

    assert mean("loss", rows[-5:]) < mean("loss", rows[:5])
    assert mean("prior_loss", rows[-5:]) < mean("prior_loss", rows[:5])
