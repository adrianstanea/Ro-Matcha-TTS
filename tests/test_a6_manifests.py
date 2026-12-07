"""A6 T3, reader equivalence on every registered manifest (umbrella docs/collab/contract/A6-brief.md §3 T3; §5: T3
covers every registered manifest, Round 1's included), Matcha.

CRITERIA (fixed before the change):

- Registry: the manifests the engine configs can name (every engine experiment, alone and with every adaptation set)
  are exactly ``REGISTERED`` below.
- For each registered manifest (CPU, read-only from ``/store``): ``read_manifest_rows`` accepts it, and
  ``[r.model_dump(exclude_unset=True) ...]`` equals ``[json.loads(line) ...]`` in length, order, every key, value and
  value type; no line holds one of the extra separators ``str.splitlines`` splits on (``read_manifest_rows`` uses
  ``splitlines()``, the old reader iterated the file); and the dataset the fork builds from it holds the same rows, in
  the same order and with the same types, as the frozen pre-change dataset's (seed 1).

Before the change these show whether the shared contract accepts every registered manifest (red there is a finding,
not something for the tests to fix). The tests assert and never print a row: failure messages carry line numbers, key
names and type names only. They skip when the manifests are not mounted (``/store``, staria containers); once mounted,
a missing registered file fails.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from a6_support import load_frozen, typed  # noqa: E402

MANIFEST_DIR = Path(os.environ.get("RO_TTS_A6_MANIFEST_DIR", "/store/manifests/swara1-round1-f30751f"))
REGISTERED_DIR = "/store/manifests/swara1-round1-f30751f"
REGISTERED = ("train", "val", "adapt_bas_10", "adapt_bas_950", "adapt_sgs_10", "adapt_sgs_950")
ADAPTS = ("bas_10", "bas_950", "sgs_10", "sgs_950")
# str.splitlines() splits on these besides \n, \r and \r\n (https://docs.python.org/3/library/stdtypes.html#str.splitlines)
EXTRA_SEPARATORS = ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", " ", " ")

mounted = pytest.mark.skipif(not MANIFEST_DIR.is_dir(), reason=f"{MANIFEST_DIR} not mounted")


def test_registered_manifests_are_the_listed_ones():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    arms = sorted(p.stem for p in (ROOT / "configs" / "experiment").glob("*.yaml") if p.stem.startswith("round"))
    arms.append("h31_b1")
    found = set()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        for arm in arms:
            for adapt in (None, *ADAPTS):
                overrides = [f"experiment={arm}"] + ([f"adapt={adapt}"] if adapt else [])
                cfg = compose("train_engine.yaml", overrides=overrides)
                for key in ("data.train_filelist_path", "data.valid_filelist_path"):
                    found.add(OmegaConf.select(cfg, key))
    assert len(arms) == 13
    assert found == {f"{REGISTERED_DIR}/{name}.jsonl" for name in REGISTERED}


def _lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:  # the old reader's iteration
        return [line for line in fh if line.strip()]


def _mismatches(got: list[dict], want: list[dict]) -> list[str]:
    """Where two row lists differ, as row numbers and key/type names (never values)."""
    out = []
    if len(got) != len(want):
        out.append(f"{len(got)} rows vs {len(want)}")
    for n, (g, w) in enumerate(zip(got, want), 1):
        if g != w:
            keys = sorted(set(g) ^ set(w))
            diff = sorted(k for k in set(g) & set(w) if g[k] != w[k])
            out.append(f"row {n}: keys only on one side {keys}, differing (type, value) at {diff}")
    return out


@mounted
@pytest.mark.parametrize("name", REGISTERED)
def test_t3_contract_reader_equals_json_loads(name):
    from ro_tts_data.contracts import read_manifest_rows

    path = MANIFEST_DIR / f"{name}.jsonl"
    assert path.is_file(), f"registered manifest {path} missing"
    error = None
    try:
        rows = read_manifest_rows(path)
    except ValueError as err:  # the message carries the input value: report location and error types only
        cause = err.__cause__
        where = str(err).split(": ", 1)[0]
        kinds = [(e["loc"], e["type"]) for e in cause.errors(include_input=False)] if cause is not None else []
        error = f"read_manifest_rows refused {where}: {kinds}"
    if error is not None:
        pytest.fail(error, pytrace=False)
    new = typed(r.model_dump(exclude_unset=True) for r in rows)
    old = typed(json.loads(line) for line in _lines(path))
    bad = _mismatches(new, old)
    assert not bad, f"{len(bad)} difference(s), first: {bad[:5]}"
    assert len(rows) > 0


@mounted
@pytest.mark.parametrize("name", REGISTERED)
def test_t3_no_extra_line_separators(name):
    text = (MANIFEST_DIR / f"{name}.jsonl").read_text(encoding="utf-8")
    found = {repr(s): text.count(s) for s in EXTRA_SEPARATORS if s in text}
    assert not found, f"extra line separators (count per character): {found}"


@mounted
@pytest.mark.parametrize("name", REGISTERED)
def test_t3_dataset_rows_equal_the_pre_change_datasets(name):
    from matcha.data.text_mel_datamodule import TextMelDataset

    path = MANIFEST_DIR / f"{name}.jsonl"
    new = TextMelDataset(path, 1, ["romanian_cleaners"], seed=1).filepaths_and_text
    old = load_frozen().TextMelDataset(path, 1, ["romanian_cleaners"], seed=1).filepaths_and_text
    bad = _mismatches(typed(new), typed(old))
    assert not bad, f"{len(bad)} difference(s), first: {bad[:5]}"
