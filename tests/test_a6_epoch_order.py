"""A6 T4, model-free part (umbrella docs/collab/contract/A6-brief.md §3 T4, last item): the batch order over a full real
epoch, the engine sampler over ``trainset`` ids, epochs 0 and 1, pinned at the pre-change commit (fork main 2368325).

CRITERIA (fixed before the change): for every registered training manifest (Round 1 train, and the four adaptation
sets with ``adapt=<set>``), run seeds 1, 2 and 3, the train set built through the engine path (``load_config`` +
``build_datamodule``) and the engine's ``ResumableBatchSampler`` (config batch size, ``effective_data_seed``,
``drop_last``) give, for epochs 0 and 1, batches of utterance ids whose sha256 equals the record captured at the
pre-change commit (tests/a6_fixtures/epoch_order_2368325.json); so does the validation set's order (the adapter
iterates it as stored). Only sha256 digests are committed, never ids or rows. The model-bearing part of T4 (per-arm
5-step trajectories) is not written here.

Capture (at the pre-change commit only): ``python tests/test_a6_epoch_order.py <out.json>`` in the arm's container.
Skips when the manifests are not mounted (``/store``, staria containers).
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

MANIFEST_DIR = Path(os.environ.get("RO_TTS_A6_MANIFEST_DIR", "/store/manifests/swara1-round1-f30751f"))
RECORDS = ROOT / "tests" / "a6_fixtures" / "epoch_order_2368325.json"
SETS = (None, "bas_10", "bas_950", "sgs_10", "sgs_950")
SEEDS = (1, 2, 3)
EPOCHS = (0, 1)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def _cfg(adapt, seed):
    from hydra import compose, initialize_config_dir

    from matcha.train_engine import load_config

    overrides = ["experiment=round1", f"seed={seed}", "engine.experiment=null"]
    if adapt is not None:
        overrides += [f"adapt={adapt}", "engine.init_from=/nonexistent/base.pt"]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=overrides))


def records(adapt, seed) -> dict:
    """``{key: sha256}`` for one training set and seed: each epoch's batches of ids, and the validation order."""
    from matcha.train_engine import build_datamodule
    from ro_tts_train.sampler import ResumableBatchSampler

    cfg = _cfg(adapt, seed)
    name = Path(cfg.data.train_filelist_path).stem
    assert Path(cfg.data.train_filelist_path).parent == MANIFEST_DIR
    dm = build_datamodule(cfg, None)
    e = cfg.engine
    sampler = ResumableBatchSampler(len(dm.trainset), e.batch_size, seed=e.effective_data_seed, drop_last=e.drop_last)
    train_ids = [r["id"] for r in dm.trainset.filepaths_and_text]
    out = {}
    for epoch in EPOCHS:
        batches = [[train_ids[i] for i in b] for b in sampler.batches(epoch)]
        assert len(batches) == len(sampler) > 0
        out[f"{name}/seed{seed}/bs{e.batch_size}/epoch{epoch}"] = _digest(batches)
    out[f"val/seed{seed}/order"] = _digest([r["id"] for r in dm.validset.filepaths_and_text])
    return out


@pytest.mark.skipif(not MANIFEST_DIR.is_dir(), reason=f"{MANIFEST_DIR} not mounted")
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("adapt", SETS, ids=lambda a: a or "train")
def test_t4_epoch_order_pinned(adapt, seed):
    pinned = json.loads(RECORDS.read_text(encoding="utf-8"))
    got = records(adapt, seed)
    assert set(got) <= set(pinned), sorted(set(got) - set(pinned))
    differ = sorted(k for k in got if got[k] != pinned[k])
    assert differ == []


def test_t4_records_cover_every_case():
    pinned = json.loads(RECORDS.read_text(encoding="utf-8"))
    names = {k.split("/", 1)[0] for k in pinned}
    assert names == {"train", "val", "adapt_bas_10", "adapt_bas_950", "adapt_sgs_10", "adapt_sgs_950"}
    assert len(pinned) == len(SEEDS) * (len(SETS) * len(EPOCHS) + 1)


if __name__ == "__main__":
    captured = {}
    for a in SETS:
        for s in SEEDS:
            captured |= records(a, s)
    Path(sys.argv[1]).write_text(json.dumps(captured, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"captured {len(captured)} records")
