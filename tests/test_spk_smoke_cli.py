"""scripts/spk_smoke.py's data guard (REVIEW collab/review d8d3008 low (2)): no RoTTS data, by construction.

Criteria, fixed before the change was run:

- every ``data.*`` and ``hydra.*`` override (with ``+``/``++``/``~``, and as ``group/sub=``) is refused before anything
  is read or written, including a renamed manifest path that does not contain "rotts" (the gap of the old substring
  match); overrides outside the reserved keys stay accepted up to the next check (the cache path);
- ``data_check`` accepts a run whose ``config.json`` names the Round 1 manifests of ``configs/data/swara_round1.yaml``
  and refuses one with any other train or val manifest, or with no ``config.json``.

CPU only, no training, no data read.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import spk_smoke  # noqa: E402

ARGS = ["--arm", "round3_spk_enc", "--cache", "/nonexistent/MANIFEST.json", "--sha256", "0" * 64,
        "--cache-mlflow-run", "x", "engine.experiment=null"]  # fmt: skip


def _exit_message(monkeypatch, tmp_path, *overrides) -> str:
    out = tmp_path / "out"
    cache = tmp_path / "cache" / "MANIFEST.json"  # exists, so the next check after the guard is its sha256
    cache.parent.mkdir()
    cache.write_text("{}", encoding="utf-8")
    args = [str(cache) if a == ARGS[3] else a for a in ARGS]
    monkeypatch.setattr(sys, "argv", ["spk_smoke.py", "--out", str(out), *args, *overrides])
    with pytest.raises(SystemExit) as exc:
        spk_smoke.main()
    assert not out.exists(), "a refused smoke must write nothing"
    return str(exc.value.code)


@pytest.mark.parametrize(
    "override",
    [
        "data.train_filelist_path=/store/manifests/other/train.jsonl",  # renamed: no "rotts" in it
        "data.valid_filelist_path=/store/manifests/eval-set/val.jsonl",
        "++data.valid_filelist_path=/x/val.jsonl",
        "+data.extra=1",
        "~data.spk_emb",
        "data.batch_size=8",
        "data=swara_round1",
        "data/sub=x",
        "hydra.searchpath=[file:///tmp/cfg]",
        "hydra/launcher=basic",
    ],
)
def test_data_and_hydra_overrides_are_refused(monkeypatch, tmp_path, override):
    msg = _exit_message(monkeypatch, tmp_path, override)
    assert "would change what the checks assume" in msg and override in msg


def test_other_overrides_pass_the_guard(monkeypatch, tmp_path):
    """Control: an override outside the reserved keys gets past the guard and stops at the cache's sha256 check."""
    msg = _exit_message(monkeypatch, tmp_path, "engine.num_workers=2")
    assert "would change" not in msg
    assert "not --sha256" in msg


def _run_dir(tmp_path, data) -> Path:
    d = tmp_path / "run"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"data": data}), encoding="utf-8")
    return d


def test_data_check_accepts_round1(tmp_path):
    want = spk_smoke.round1_manifests()
    assert want["train_filelist_path"].endswith("/train.jsonl") and want["valid_filelist_path"].endswith("/val.jsonl")
    assert spk_smoke.data_check(_run_dir(tmp_path, dict(want, batch_size=16)))["ok"]


@pytest.mark.parametrize("key", ["train_filelist_path", "valid_filelist_path"])
def test_data_check_refuses_other_manifests(tmp_path, key):
    data = spk_smoke.round1_manifests() | {key: "/store/manifests/other/x.jsonl"}
    assert not spk_smoke.data_check(_run_dir(tmp_path, data))["ok"]


def test_data_check_refuses_a_run_without_config(tmp_path):
    assert not spk_smoke.data_check(tmp_path)["ok"]
