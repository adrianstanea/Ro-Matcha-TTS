"""Round 1-2 wiring checks on CPU: manifest loading, stress batching and the S2 embedding.

Needs the frozen manifests mounted at /store (bogdan-* containers) and the shared frontend on
PYTHONPATH (packages/ro_tts_frontend/src in the dissertation repo).

S2 (round2_s2) is R1-spk plus stress ids (research/26 §3.1, contract/exit-codes): its datamodule gets the speaker
map of the manifest (the 16 validation speakers, as the engine builds it) and its encoder the speaker embedding.
"""

import math
import os
from pathlib import Path

import pytest
import torch

MANIFEST = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
CONFIGS = Path(__file__).resolve().parents[1] / "configs"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="round1 manifest not mounted")


def _cfg(experiment):
    from hydra import compose, initialize_config_dir

    overrides = [
        f"experiment={experiment}",
        f"data.train_filelist_path={MANIFEST}",
        f"data.valid_filelist_path={MANIFEST}",
        "data.batch_size=2",
        "data.num_workers=0",
        "model.decoder.num_mid_blocks=1",
    ]
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose(config_name="train_engine.yaml", overrides=overrides)


def _batch_and_model(experiment):
    import hydra

    from ro_tts_data.speakers import SpeakerMap, manifest_speakers

    cfg = _cfg(experiment)
    speakers = None
    if cfg.data.n_spks > 1:  # a speaker arm: the map of the manifest, as matcha.train_engine.speaker_map builds it
        speakers = SpeakerMap.build(manifest_speakers(str(MANIFEST)), n_spks=cfg.data.n_spks).index
    dm = hydra.utils.instantiate(cfg.data, speaker_map=speakers)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg.model)
    return batch, model


@pytest.mark.parametrize("experiment", ["round1", "round1_marks", "round2_s2"])
def test_forward_loss_is_finite(experiment):
    batch, model = _batch_and_model(experiment)
    losses = model.get_losses(batch)
    assert all(math.isfinite(v.item()) for v in losses.values()), losses


def test_round1_has_no_stress_parameters_and_zero_stress():
    batch, model = _batch_and_model("round1")
    assert model.encoder.stress_emb is None
    assert int(batch["stress"].sum()) == 0


def test_round2_s2_starts_identical_to_baseline():
    batch, model = _batch_and_model("round2_s2")
    assert model.encoder.stress_emb.weight.shape[0] == 3 and model.n_spks == 16
    assert int((batch["stress"] == 1).sum()) > 0
    x, xl = batch["x"], batch["x_lengths"]
    model.eval()
    with torch.no_grad():
        spks = model.spk_emb(batch["spks"])  # S2 is a speaker arm (research/26 §3.1)
        with_stress = model.encoder(x, xl, spks, batch["stress"])
        without = model.encoder(x, xl, spks, None)
    for a, b in zip(with_stress, without):
        assert torch.equal(a, b)


def test_marks_arm_adds_only_mark_tokens():
    import hydra

    sets = {}
    for exp in ("round1", "round1_marks"):
        dm = hydra.utils.instantiate(_cfg(exp).data)
        dm.setup()
        sets[exp] = dm.trainset
    for i in range(4):
        none, marks = sets["round1"][i], sets["round1_marks"][i]
        assert none["filepath"] == marks["filepath"]
        n_marks = sum(marks["x_text"].count(m) for m in "ˈˌ")
        # add_blank doubles every symbol, so each mark adds two tokens
        assert marks["x"].shape[-1] - none["x"].shape[-1] == 2 * n_marks
