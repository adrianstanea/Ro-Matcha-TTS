"""Audit C5 (research/30 section 2) and the M0-M1 mel contract (ro_tts_data.mel_contract).

CRITERIA (fixed before the first run):

- The run config refuses any mel/audio field that differs from ``CONTRACT_V1`` (22,050 Hz, 80 bands,
  n_fft/hop/win 1024/256/1024, 0-8 kHz), and every Round arm validates as it is.
- Conformance: Matcha's extractor (``matcha.utils.audio.mel_spectrogram`` with the arguments the
  datamodule passes, read from the round1 data config) on ``mel_contract_probe()`` matches ``REFERENCE``
  (BigVGAN v2 ``meldataset.get_mel_spectrogram`` at the pinned Hub revision) within ``CONFORMANCE_ATOL``,
  CPU fp32. The reference code is read from a local Hugging Face cache only (never downloaded here); when
  it isn't cached, the test is skipped and says where it looked.
"""

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from ro_tts_data.mel_contract import CONFORMANCE_ATOL, CONTRACT_V1, REFERENCE, mel_contract_probe

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.train_engine import load_config  # noqa: E402


def cfg(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=list(overrides)))


@pytest.mark.parametrize("arm", ["round1", "round1_marks", "round1_spk", "round2_s2"])
def test_round_arms_follow_the_contract(arm):
    s2_labels = ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"] if arm == "round2_s2" else []  # A4 (research/26)
    d = cfg(f"experiment={arm}", *s2_labels).data
    assert (d.sample_rate, d.n_feats, d.n_fft, d.hop_length, d.win_length, d.f_min, d.f_max) == (
        CONTRACT_V1.sample_rate,
        CONTRACT_V1.n_mels,
        CONTRACT_V1.n_fft,
        CONTRACT_V1.hop_length,
        CONTRACT_V1.win_length,
        CONTRACT_V1.fmin,
        CONTRACT_V1.fmax,
    )


@pytest.mark.parametrize(
    "override",
    [
        "data.sample_rate=24000",
        "data.n_feats=100",
        "data.n_fft=2048",
        "data.hop_length=300",
        "data.win_length=800",
        "data.f_min=20",
        "data.f_max=11025",
    ],
)
def test_drifted_mel_settings_are_refused(override):
    field = override.split("=")[0].split(".")[1]
    with pytest.raises(ValidationError, match=r"mel contract mel-contract-1 needs") as err:
        cfg("experiment=round1", override)
    assert any(e["loc"] == ("data", field) for e in err.value.errors())


def _reference_snapshot() -> tuple[Path | None, list[Path]]:
    """The cached Hub snapshot named by REFERENCE ("<repo>@<revision>:<module>.<function>")."""
    repo_rev = REFERENCE.split(":", 1)[0]
    repo, revision = repo_rev.split("@")
    roots = [Path(p) for p in (os.environ.get("HF_HUB_CACHE"),) if p]
    roots += [Path(p) / "hub" for p in (os.environ.get("HF_HOME"), "/store/cache/hf") if p]
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    folder = "models--" + repo.replace("/", "--")
    for root in roots:
        snap = root / folder / "snapshots" / revision
        if (snap / "meldataset.py").exists() and (snap / "config.json").exists():
            return snap, roots
    return None, roots


@pytest.fixture(scope="module")
def reference_mel():
    snap, roots = _reference_snapshot()
    if snap is None:
        pytest.skip(
            f"{REFERENCE.split(':')[0]} not in a local Hugging Face cache (looked in {[str(r) for r in roots]})"
        )
    module, function = REFERENCE.rsplit(":", 1)[1].split(".")
    saved = {k: sys.modules.pop(k) for k in (module, "env") if k in sys.modules}
    sys.path.insert(0, str(snap))
    try:
        get_mel = getattr(importlib.import_module(module), function)
    finally:
        sys.path.remove(str(snap))
        for k in (module, "env"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    h = SimpleNamespace(**json.loads((snap / "config.json").read_text()))
    return get_mel, h


def test_matcha_mel_matches_the_contract_reference(reference_mel):
    from matcha.utils.audio import mel_spectrogram

    get_mel, h = reference_mel
    assert (h.sampling_rate, h.num_mels, h.n_fft, h.hop_size, h.win_size, h.fmin, h.fmax) == (
        22050, 80, 1024, 256, 1024, 0, 8000,
    )  # fmt: skip
    d = cfg("experiment=round1").data
    wav = torch.from_numpy(mel_contract_probe()).unsqueeze(0)  # (1, T) float32, as get_mel reads a file
    ours = mel_spectrogram(
        wav, d.n_fft, d.n_feats, d.sample_rate, d.hop_length, d.win_length, d.f_min, d.f_max, center=False
    )  # the datamodule's call (TextMelDataset.get_mel), before its mean/std normalisation
    with torch.inference_mode():
        ref = get_mel(wav, h)
    assert ours.dtype == ref.dtype == torch.float32 and ours.shape == ref.shape == (1, 80, 86)
    assert (ours - ref).abs().max().item() <= CONFORMANCE_ATOL
