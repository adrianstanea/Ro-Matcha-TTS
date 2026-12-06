"""H3.1 arm B1, the deferred engineering gates of tests/test_h31_b1.py (research/32 §8): ADR 0013 A0-A3 resume
bitwise for ``experiment=h31_b1`` through the engine (``python -m matcha.train_engine``), mirroring
tests/test_engine_resume_s5.py. The same file is the CPU check and the V100 gate (D2, with P4's fp16 path). D1 (cache
determinism) is not tested here: re-extracting train/val gave byte-identical shards (docs/collab/contract/
H31-features-result.md §v2).

CRITERIA (fixed before these tests were run):

- Data: as tests/test_engine_resume_s5.py, one real Round 1 validation row of each of 10 speakers, each a different
  sentence (10 rows, batch 2 -> 5 batches per epoch, validation every 5 steps on the same rows), ``data.n_spks=10``.
- Features: with ``H31_FEATURES_DIR`` unset, a toy shard written here (standard-normal fp16 vectors, one per
  whitespace word of the row's text, a non-decreasing word index over the row's encoded tokens, cache key
  ``"b" * 64``). With ``H31_FEATURES_DIR`` set (the V100 gate: ``/store/features/h31/v2/bert-cased-L9-12``), the real
  v2 val shard (the rows come from the val manifest) for both shards, with its cache key and z-score statistics
  hash (``V2_CACHE_KEY``, ``V2_ZSCORE_STATS``); the statistics file must hash to the latter, the shard must hold all
  10 rows, and each row must map at least one token to a word (else its features would be all zero).
- A/A: two uninterrupted 8-step runs match bit for bit in every logged value (losses, grad norm, lr, AMP scale,
  validation losses) and in the final model, optimizer, scheduler, GradScaler, step, sampler, adapter and RNG state.
  B1's new weights trained: ``encoder.word_proj_mu`` and ``encoder.word_proj_dp`` (zero at init) are nonzero.
- Resume: runs stopped after step 3 (mid-epoch) and step 5 (epoch boundary, right after a validation), then resumed,
  match control A bit for bit in all of these; ``P_mu`` and ``P_d`` are named explicitly. Feature dropout (0.1, as
  pre-registered) draws from the global RNG, so the RNG restore is exercised.

Device from the environment, as tests/test_engine_resume_s5.py: ``MATCHA_TEST_DEVICE=cuda`` is the V100 gate (fp16 AMP
+ GradScaler, deterministic, eager: ``compile=false`` is the fixed Matcha setting); the default ``cpu`` hides the GPUs
from the runs and trains fp32 (``engine.mixed_precision=no``). ``segments.json`` proves the device.
"""

import hashlib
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
FEATURES_DIR = os.environ.get("H31_FEATURES_DIR")  # unset: toy features
pytestmark = [
    pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted"),
    pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU"),
]
assert DEVICE in ("cpu", "cuda"), DEVICE
STEPS = 8
SEED = 3
N_TRAIN_SPK = 10
DIM = 768
TOY_CACHE_KEY, TOY_ZSCORE_STATS = "b" * 64, "a" * 64
V2_CACHE_KEY = "3cb1d553a568867508e7f765a16a28bc6b1078afbd306503775f7e5aacb5fe7e"  # /store/features/h31/v2/...-L9-12
V2_ZSCORE_STATS = "93ea75f650007a3086030552119bdbbeb8893db4cd52b727d3918e1587522d5e"  # sha256 of zscore_stats
VOLATILE = ("time", "elapsed")  # wall clock differs by design
TRAINING_STATE = ("model", "optimizer", "schedulers", "scaler", "step", "sampler", "adapter", "rng")
WORD_KEYS = ("encoder.word_proj_mu", "encoder.word_proj_dp")  # B1's new weights, P_mu and P_d


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _toy_items(rows):
    """utt_id -> (fp16 (W, 768) standard normal, int16 (T,) word index over 1..W, non-decreasing, each word used)."""
    from ro_tts_frontend import encode

    g = torch.Generator().manual_seed(0)
    items = {}
    for r in rows:
        t = len(encode(r["phonemes"], r["text"], stress_mode="none", add_blank=True).tokens)
        w = min(len(r["text"].split()), t)
        idx = torch.sort(torch.randint(1, w + 1, (t,), generator=g)).values
        idx[:w] = torch.arange(1, w + 1)
        items[r["id"]] = (torch.randn(w, DIM, generator=g).to(torch.float16), torch.sort(idx).values.to(torch.int16))
    return items


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """(train manifest, shard, cache_key, zscore_stats) for the 10 rows."""
    from ro_tts_data.word_features import ShardReader, write_shard

    by_spk = defaultdict(list)
    for line in VAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_spk[row["speaker"]].append(row)
    speakers = sorted(by_spk)
    assert len(speakers) > N_TRAIN_SPK
    d = tmp_path_factory.mktemp("h31_manifests")
    train, seen = [], set()  # one row of each of 10 speakers, each a different sentence (as the S5 test)
    for s in speakers[1 : N_TRAIN_SPK + 1]:
        train.append(next(r for r in by_spk[s] if r["text"] not in seen))
        seen.add(train[-1]["text"])
    _write(d / "train.jsonl", train)
    if FEATURES_DIR is None:
        shard, key, stats = d / "features.safetensors", TOY_CACHE_KEY, TOY_ZSCORE_STATS
        write_shard(shard, _toy_items(train), cache_key=key)
    else:
        fdir = Path(FEATURES_DIR)
        shard, key, stats = fdir / "val.safetensors", V2_CACHE_KEY, V2_ZSCORE_STATS
        assert hashlib.sha256((fdir / "zscore_stats.safetensors").read_bytes()).hexdigest() == stats
    reader = ShardReader(shard, expect_cache_key=key)
    assert reader.dim == DIM
    for r in train:  # every row is in the shard and gets nonzero features (a flagged item maps all tokens to 0)
        feats, idx = reader.get(r["id"])
        assert idx.max() > 0 and feats.any(), r["id"]
    return d / "train.jsonl", shard, key, stats


def _run(data, root, *extra):
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    train, shard, key, stats = data
    cmd = [
        sys.executable, "-m", "matcha.train_engine", "experiment=h31_b1", f"seed={SEED}",
        f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}", f"data.n_spks={N_TRAIN_SPK}",
        f"data.word_features.zscore_stats={stats}", f"data.word_features.cache_key={key}",
        f"data.word_features.train_shard={shard}", f"data.word_features.valid_shard={shard}",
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


@pytest.fixture(scope="module")
def controls(data, tmp_path_factory):
    roots = [tmp_path_factory.mktemp(n) for n in ("h31_control_a", "h31_control_b")]
    for r in roots:
        _run(data, r)
    return roots


def test_aa_controls_match_bitwise(data, controls):
    a, b = controls
    rows = _rows(a)
    assert [r["step"] for r in rows if "loss" in r] == list(range(1, STEPS + 1))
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
    _, shard, key, stats = data
    assert cfg["arm"] == "h31_b1" and cfg["model"]["word_features"]["dim"] == DIM
    wf = cfg["data"]["word_features"]
    assert (wf["cache_key"], wf["zscore_stats"], wf["train_shard"], wf["valid_shard"]) == (key, stats, str(shard),
                                                                                           str(shard))  # fmt: skip
    assert len(fa["adapter"]["speaker_map"]["speakers"]) == N_TRAIN_SPK
    for k in WORD_KEYS:  # zero at init (zeros_no_rng): nonzero only if the features reached them and they trained
        assert fa["model"][k].shape == (256, DIM) and fa["model"][k].any(), k


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(data, controls, tmp_path, stop_at):
    _run(data, tmp_path, f"engine.stop_after_step={stop_at}")
    assert _status(tmp_path) == "stopped" and max(r["step"] for r in _rows(tmp_path)) == stop_at
    _run(data, tmp_path)
    assert _status(tmp_path) == "finished" and _gpus_per_segment(tmp_path) == {int(DEVICE == "cuda")}
    assert _rows(tmp_path) == _rows(controls[0])
    ref, new = _final(controls[0]), _final(tmp_path)
    for k in WORD_KEYS:  # B1's weights by name (also covered by the whole state_dict below)
        assert torch.equal(new["model"][k].cpu(), ref["model"][k].cpu()), k
    for k in TRAINING_STATE:
        assert _same(new[k], ref[k]), k
