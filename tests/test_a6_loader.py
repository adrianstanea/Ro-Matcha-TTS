"""A6 gates-first tests (umbrella docs/collab/contract/A6-brief.md §3 and §5, signed by THESIS 2026-12-07), Matcha.

Written and run at the pre-change commit (fork main 2368325) before the loader is edited. The change (option A):
``TextMelDataset`` reads its manifest through ``ro_tts_data.contracts.read_manifest_rows`` (``model_dump(exclude_unset=
True)``) and replaces ``random.seed(seed); random.shuffle(rows)`` with ``random.Random(seed).shuffle(rows)``, one fresh
instance per dataset, still keyed on ``data.seed`` (§5 ruling 4).

CRITERIA (fixed before the change):

- T1, global-RNG invariance: from sentinel states of Python's, NumPy's and torch's global RNGs, building the train
  and val datasets (the engine path, ``build_datamodule``) and iterating one epoch of each through the engine's
  DataLoader (num workers 0 and 2) leaves all three states unchanged. RED before the change (``random.seed`` in
  ``__init__``), green after. ``test_t1_iteration_alone`` (diagnostic) isolates the iteration: green before and after.
- T2, order pin (differential, no constant): the ids of the train and val sets built through the engine path
  (``load_config`` + ``build_datamodule``) equal those of the frozen pre-change ``TextMelDataModule`` keyed on the run
  seed (the pin's rule: ``data.seed`` equals ``seed``), for seeds 1, 3 and 1234; and with ``engine.data_seed`` set to
  another value (no registered run sets it). The order is never the file order (a no-shuffle mutant is visible).
  Green before (old == old); after, it compares old against new.
- T3b, stricter reader (synthetic): building a dataset from a manifest with an unknown key, or with an empty ``text``,
  raises ``ValueError`` naming ``<path>:<line>:``. RED before (``json.loads`` accepts both): the intended behaviour
  change. ``test_t3_rows_key_identical`` (synthetic): a dataset's rows equal ``json.loads``'s rows key for key and type
  for type (rows without the optional keys included), green before and after; a ``model_dump()`` without
  ``exclude_unset`` turns it red.

The real-manifest part of T3 is tests/test_a6_manifests.py. Fixtures are synthetic ASCII (tests/a6_support.py).
"""

import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import ro_tts_frontend  # noqa: E402,F401  imported before any sentinel: get_datapoint imports it lazily

from a6_support import (  # noqa: E402
    engine_loader,
    file_ids,
    ids,
    load_frozen,
    make_rows,
    rng_snapshot,
    set_sentinels,
    typed,
    write_manifest,
)
from matcha.data.text_mel_datamodule import TextMelBatchCollate, TextMelDataset  # noqa: E402
from matcha.train_engine import build_datamodule, load_config  # noqa: E402
from ro_tts_data.contracts import read_manifest_rows  # noqa: E402

N_TRAIN, N_VAL = 72, 66  # >= 64 rows (brief §3 T1); different sizes so a train/val mix-up shows
BATCH = 8


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    d = tmp_path_factory.mktemp("a6m")
    train = write_manifest(d / "train.jsonl", make_rows("tr", N_TRAIN, d / "wavs"))
    val = write_manifest(d / "val.jsonl", make_rows("va", N_VAL, d / "wavs"))
    return {"train": train, "val": val}


def load(manifests, seed, *extra):
    from hydra import compose, initialize_config_dir

    overrides = [
        "experiment=round1",
        f"seed={seed}",
        f"data.train_filelist_path={manifests['train']}",
        f"data.valid_filelist_path={manifests['val']}",
        f"data.batch_size={BATCH}",
        "data.num_workers=0",
        "engine.experiment=null",
        *extra,
    ]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=overrides))


def old_datamodule(cfg, shuffle_seed):
    """The frozen pre-change datamodule on ``cfg.data``, its ``seed`` set as the pin sets it (the run seed)."""
    data = cfg.data.model_dump(by_alias=True)
    data.pop("_target_")
    data.pop("spk_emb", None)
    data["seed"] = shuffle_seed
    dm = load_frozen().TextMelDataModule(**data, speaker_map=None)
    dm.setup()
    return dm


# --- T1 ------------------------------------------------------------------------------------------------------------


def _iterate_epoch(dm, cfg, num_workers):
    collate = TextMelBatchCollate(cfg.data.n_spks)
    seen = 0
    for ds in (dm.trainset, dm.validset):
        loader = engine_loader(
            ds, collate, seed=cfg.engine.effective_data_seed, batch_size=BATCH, num_workers=num_workers
        )
        for batch in loader:
            seen += batch["x"].shape[0]
    return seen


@pytest.mark.parametrize("num_workers", [0, 2])
def test_t1_global_rng_invariance(manifests, num_workers):
    cfg = load(manifests, 1)
    before = set_sentinels()
    dm = build_datamodule(cfg, None)
    after_build = rng_snapshot()
    seen = _iterate_epoch(dm, cfg, num_workers)
    after_epoch = rng_snapshot()
    assert seen == (N_TRAIN // BATCH + N_VAL // BATCH) * BATCH  # one full epoch of each set went through
    changed = [n for n, a, b in zip(("python", "numpy", "torch"), before, after_build) if a != b]
    assert changed == [], f"building the datasets moved the global RNG(s) {changed}"
    changed = [n for n, a, b in zip(("python", "numpy", "torch"), before, after_epoch) if a != b]
    assert changed == [], f"iterating one epoch moved the global RNG(s) {changed}"


@pytest.mark.parametrize("num_workers", [0, 2])
def test_t1_iteration_alone_leaves_global_rng(manifests, num_workers):
    """Diagnostic: the datasets are built before the sentinels, so only the engine DataLoader's epoch is measured."""
    cfg = load(manifests, 1)
    dm = build_datamodule(cfg, None)
    before = set_sentinels()
    _iterate_epoch(dm, cfg, num_workers)
    changed = [n for n, a, b in zip(("python", "numpy", "torch"), before, rng_snapshot()) if a != b]
    assert changed == []


# --- T2 ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 3, 1234])
def test_t2_order_pinned_to_the_pre_change_loader(manifests, seed):
    cfg = load(manifests, seed)
    new = build_datamodule(cfg, None)
    old = old_datamodule(cfg, seed)
    assert ids(new.trainset) == ids(old.trainset)
    assert ids(new.validset) == ids(old.validset)
    # the fixture separates a no-shuffle mutant
    assert ids(old.trainset) != file_ids(manifests["train"])
    assert ids(old.validset) != file_ids(manifests["val"])


def test_t2_split_data_seed_keeps_the_run_seed_order(manifests):
    """§5 ruling 4: the pre-shuffle stays keyed on ``data.seed`` (the run seed), not on ``engine.data_seed``."""
    seed, data_seed = 3, 99
    cfg = load(manifests, seed, f"+engine.data_seed={data_seed}")
    assert cfg.engine.effective_data_seed == data_seed and cfg.data.seed == seed
    new = build_datamodule(cfg, None)
    old = old_datamodule(cfg, seed)
    assert ids(new.trainset) == ids(old.trainset)
    assert ids(new.validset) == ids(old.validset)
    # the fixture separates a data_seed-keyed mutant
    other = old_datamodule(cfg, data_seed)
    assert ids(other.trainset) != ids(old.trainset) and ids(other.validset) != ids(old.validset)


def test_t2_fixture_separates_a_shared_random_for_train_and_val(manifests):
    """Fixture check for the mutant 'one Random(seed) shared by train and val': its val order differs from the fresh
    instance's, so test_t2_order_pinned_to_the_pre_change_loader turns red on it."""
    seed = 1
    rng = random.Random(seed)
    train, val = file_ids(manifests["train"]), file_ids(manifests["val"])
    rng.shuffle(train)
    rng.shuffle(val)
    fresh = file_ids(manifests["val"])
    random.Random(seed).shuffle(fresh)
    assert val != fresh


# --- T3b and synthetic T3 ---------------------------------------------------------------------------------------------


def _dataset(path):
    return TextMelDataset(path, 1, ["romanian_cleaners"], seed=1)


@pytest.mark.parametrize("defect", ["extra_key", "empty_text"])
def test_t3b_dataset_refuses_an_invalid_row(tmp_path, defect):
    rows = make_rows("bad", 4)
    if defect == "extra_key":
        rows[2]["unexpected"] = "x"
    else:
        rows[2]["text"] = ""
    path = write_manifest(tmp_path / f"{defect}.jsonl", rows)
    with pytest.raises(ValueError, match=re.escape(f"{path}:3:")):
        read_manifest_rows(path)  # the contract refuses the fixture (control)
    with pytest.raises(ValueError, match=re.escape(f"{path}:3:")):
        _dataset(path)


def test_t3_rows_key_identical(tmp_path):
    rows = make_rows("ok", 12, tmp_path / "wavs")
    assert any("duration" not in r for r in rows) and any("duration" in r for r in rows)
    path = write_manifest(tmp_path / "ok.jsonl", rows)
    got = sorted(_dataset(path).filepaths_and_text, key=lambda r: r["id"])
    assert typed(got) == typed(sorted(rows, key=lambda r: r["id"]))
