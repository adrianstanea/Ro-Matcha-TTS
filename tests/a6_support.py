"""Shared helpers of the A6 gates-first tests (umbrella docs/collab/contract/A6-brief.md §3): synthetic ASCII manifests,
the pre-change module frozen at the A6 branch base, global-RNG snapshots and the engine's DataLoader construction.

Not collected by pytest (no ``test_`` prefix). Fixtures are synthetic ASCII only: no manifest row of the corpus is
copied here or printed by the tests.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from ro_tts_train.sampler import ResumableBatchSampler, WorkerSeededBatches, WorkerSeededDataset

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

# The pre-change loader, frozen at the A6 branch base (fork main pin 2368325, umbrella main 2c7c7fe). Committed as a
# fixture, not read from git at test time: the verify trees on staria are git-archive extractions without the history.
# tests/test_a6_frozen_pin.py checks the sha256 below and, where the history is present, the blob at the pin.
PIN = "2368325ee2e04e118d1130fad2e391181b252fd1"
PIN_PATH = "matcha/data/text_mel_datamodule.py"
FROZEN = TESTS / "a6_frozen" / "text_mel_datamodule_2368325.py"
FROZEN_SHA256 = "99eb6ffcc0dc6a2ecf0f004f63734e962002ccdeae1bad784560039298a323ef"

SAMPLE_RATE = 22050
_WORDS = ("tata", "mama", "casa", "pere", "nori", "lume", "sare", "vara", "dor", "lac", "pom", "zi")


def load_frozen():
    """The pre-change ``text_mel_datamodule`` as its own module (its imports resolve to the current package)."""
    name = "a6_frozen_text_mel_datamodule_2368325"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, FROZEN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_rows(prefix: str, n: int, wav_dir: Path | None = None) -> list[dict]:
    """``n`` valid manifest rows (``ro_tts_data.contracts.ManifestRow``), ASCII text and phonemes. Even rows carry the
    optional ``sample_rate``/``duration``/``sha256``, odd rows leave them out (so key-identity is exercised). With
    ``wav_dir`` each row gets a short deterministic wav (lengths vary, so batches pad)."""
    rows = []
    rng = np.random.default_rng(20261207)  # a private generator: the global RNGs are not touched
    for i in range(n):
        words = [_WORDS[(i * 7 + k * 3) % len(_WORDS)] for k in range(2 + i % 3)]
        text = " ".join(words) + "."
        audio = f"/nonexistent/{prefix}{i:03d}.wav"
        extra = {}
        if wav_dir is not None:
            wav_dir.mkdir(parents=True, exist_ok=True)
            n_samples = SAMPLE_RATE // 5 + 97 * (i % 11)
            wav = wav_dir / f"{prefix}{i:03d}.wav"
            sf.write(wav, (0.1 * rng.standard_normal(n_samples)).astype(np.float32), SAMPLE_RATE)
            audio = str(wav)
            if i % 2 == 0:
                extra = {
                    "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                    "sample_rate": SAMPLE_RATE,
                    "duration": n_samples / SAMPLE_RATE,
                }
        rows.append(
            {
                "id": f"{prefix}{i:03d}",
                "speaker": "spk0",
                "audio": audio,
                "audio_source": "original",
                "text": text,
                "text_seen_in_train": False,
                **extra,
                "phonemes": text,
            }
        )
    return rows


def write_manifest(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def ids(dataset) -> list[str]:
    return [r["id"] for r in dataset.filepaths_and_text]


def file_ids(path: Path) -> list[str]:
    return [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def typed(rows) -> list[dict]:
    """Rows as ``{key: (type name, value)}``: dict equality alone takes ``3 == 3.0`` and ``True == 1``."""
    return [{k: (type(v).__name__, v) for k, v in r.items()} for r in rows]


def rng_snapshot() -> tuple:
    """Python's, NumPy's and torch's global RNG states, in a form ``==`` compares exactly."""
    np_state = np.random.get_state()
    return (
        random.getstate(),
        (np_state[0], np_state[1].tobytes(), *np_state[2:]),
        torch.get_rng_state().numpy().tobytes(),
    )


def set_sentinels() -> tuple:
    random.seed(12345)
    np.random.seed(23456)
    torch.manual_seed(34567)
    return rng_snapshot()


def engine_loader(dataset, collate, *, seed: int, batch_size: int, num_workers: int) -> DataLoader:
    """The training DataLoader exactly as ``ro_tts_train.Engine.__init__`` builds it (umbrella
    packages/ro_tts_train/src/ro_tts_train/engine.py:275-291 at main 2c7c7fe): the resumable sampler seeded with the
    data seed, the worker-seeded wrappers when ``num_workers > 0``, a private generator. ``Engine`` itself is not
    built: its ``__init__`` seeds the global RNGs on purpose (``set_seed``), which would hide the dataset's mutation."""
    sampler = ResumableBatchSampler(len(dataset), batch_size, seed=seed, drop_last=True)
    batches, data = sampler, dataset
    if num_workers > 0:
        batches, data = WorkerSeededBatches(sampler), WorkerSeededDataset(dataset)
    return DataLoader(
        data,
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=num_workers,
        generator=torch.Generator(),
        pin_memory=False,
    )
