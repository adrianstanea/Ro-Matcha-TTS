"""S5 gate P0, "every existing arm is unchanged" (docs/collab/contract/S5-G1-brief.md; research/35 §2).

CRITERIA (fixed in this file before the S5 code was run; the expected values were computed from the S5 **base**, the
A4′ fork commit Ro-Matcha-TTS ``a11d43c`` (launch pin 4123e73 plus A4′: round2_s2 = R1-spk plus 4 stress ids,
research/26 §3.1 and A15 b), in ``bogdan/ro-tts-matcha:latest`` on staria, CPU, by running this file as a script
there; it imports nothing that the base lacks. The first version of this file pinned the launch pin 649e8f9; S5 was
rebased onto the A4′ commit, so the base moved with it):

- For every existing arm (round1, round1_marks, round2_s2 with a sidecar config and a 16-speaker map, round1_spk with
  a 16-speaker map,
  i.e. H3.1's B0 at ``word_features.dim`` 0, and h31_b1 with a dummy feature cache), after
  ``accelerate.utils.set_seed(1)`` the model the adapter builds has the same ``state_dict`` (names, order, dtypes,
  shapes, bytes), and the global CPU RNG is in the same state afterwards (no extra draws).
- The resolved config (``MatchaRunConfig.model_dump(mode="json", by_alias=True)``, which ``train_engine`` writes to
  the run dir, MLflow and every export's ``config``) and ``identity_config(speaker_state)`` (as ``train_engine``
  hashes it) are the same JSON, byte for byte (sha256 of the sorted-key dump).
- Step 0 of round1_spk (full size, train mode, a fixed ragged batch of 3, global seed 5 before the forward): the
  three losses, every parameter gradient after ``backward`` of their sum, and the RNG state afterwards are the same
  bytes.
- R1-spk inference (P5, "an R1-spk export is unaffected"): a tiny R1-spk export trained by the engine (the
  ``make_export`` of tests/test_backend.py, round1 manifest rows) has the same weights, and ``MatchaBackend`` gives
  the same mel for a fixed item and seed, byte for byte.

The existing fingerprint, porting-gate, H3.1 and resume tests are kept with their assertions unchanged as well.

    python tests/test_s5_unchanged.py   # prints the values of the current code
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

SEED = 1
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
ARMS = ("round1", "round1_marks", "round2_s2", "round1_spk", "h31_b1")
SPEAKER_ARMS = ("round1_spk", "h31_b1", "round2_s2")  # research/26 §3.1: S2 is R1-spk plus stress ids
# computed at the A4′ base a11d43c in bogdan/ro-tts-matcha:latest (ee1707dac48a), CPU, 2026-12-05 (module docstring)
EXPECTED = {
    "state": {
        "round1": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "round1_marks": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "round2_s2": "d1d0078be191f54c8a90d586eba68f15ab6254fe08454da4c4163fd274e3c56e",
        "round1_spk": "521ef5c3aa5937aa2b9e75f54cc64cb53840977275d0895362bf87565efedcd8",
        "h31_b1": "d4a8ccc54657e6fb1299df301c12e9012f96fecdcc24c926e569f8c3fcbdb0b5"
    },
    "rng": {
        "round1": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "round1_marks": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "round2_s2": "7dcf43b1eb33a5accb63a40733c0434e0579cdee4551931518cbbaaa0af5fa87",
        "round1_spk": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "h31_b1": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3"
    },
    "config": {
        "round1": "a8328f720163238b00af4ff6fc9edfcac95de397f6d749bb90614b81f267584a",
        "round1_marks": "baca3764856d6c9404b911fab72735d5da84d8316746f222d0ba1a328aa4d51c",
        "round2_s2": "df471cff43178a0cb733d4998ff325e9abda78014e950fe0ae5da2b423aea0e4",
        "round1_spk": "d80ef7b23d8a9ed165d86138a35cc35e6f9be5d5e325e0664348e099cce7edd6",
        "h31_b1": "8d8cfc105eb40d3ab57a3facea832740aa1ca80d35439310dfa8774d03139a4b"
    },
    "identity": {
        "round1": "8e78b87788359e2cb77b81e61f8f298fee6f818adb1c50329236be4a5354a025",
        "round1_marks": "80e59e0c107c45c18c34042b2fe0add4cca3b35ef771940837c219905b6351a3",
        "round2_s2": "b27d06b0235a20dfa9a4d5a3a3d2e896263e7ce7311c9a4d7080476787b2f407",
        "round1_spk": "fe294fd24b066bff05b69d958f79943029a48a8921af187856e2e457b07954bf",
        "h31_b1": "e87f0afd43e63ee894fa87e3409ab1a0dc7aac73cd0af7f839dd54ddc5711273"
    },
    "step0_round1_spk": "f342d0f812661b5cb19db7a8c7a108d53c6e03a0a9151ca675385542d7bde261",
    "r1spk_inference": {
        "weights": "5807ad5f6351042efd38a406662884a0c872f66cf758b1419db1dc3d5402f414",
        "mel": "236ae5d5f0d705c7f40f2b9b161f76aa2b645312fdf14aacdb7f477ede5ce5f2"
    }
}
EXTRA = {  # A4 and A15: round2_s2 names its A4′ sidecar; h31_b1 its (dummy) feature cache. Neither is read to build the model.
    "round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"],
    "h31_b1": [
        "data.word_features.zscore_stats=" + "a" * 64, "data.word_features.cache_key=" + "b" * 64,
        "data.word_features.train_shard=/tmp/none.safetensors", "data.word_features.valid_shard=/tmp/none.safetensors",
    ],
}  # fmt: skip
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")


def _sha(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def fingerprint(named) -> str:
    def chunks():
        for name, value in named:
            yield f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode()
            yield value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    return _sha(chunks())


def json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cfg(arm: str, *extra: str):
    from hydra import compose, initialize_config_dir

    from matcha.train_engine import load_config

    overrides = [f"experiment={arm}", f"seed={SEED}", *EXTRA.get(arm, []), *extra]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=overrides))


def speakers_for(arm: str):
    if arm not in SPEAKER_ARMS and arm != "round2_s5":
        return None
    from ro_tts_data.speakers import SpeakerMap

    return SpeakerMap.build(SPEAKERS, n_spks=16, val_speakers=SPEAKERS[:3])


def build(arm: str, *extra: str):
    from accelerate.utils import set_seed

    from matcha.adapter import MatchaAdapter

    c = cfg(arm, *extra)
    speakers = speakers_for(arm)
    set_seed(c.seed)
    model = MatchaAdapter(c, speakers=speakers).build_model()
    return c, speakers, model, torch.get_rng_state()


def observe(arm: str) -> dict:
    c, speakers, model, rng = build(arm)
    return {
        "state": fingerprint(model.state_dict().items()),
        "rng": hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
        "config": json_sha(c.model_dump(mode="json", by_alias=True)),
        "identity": json_sha(c.identity_config(speakers.state() if speakers else None)),
    }


def ragged_batch() -> dict:
    g = torch.Generator().manual_seed(7)
    x_lengths, y_lengths = torch.tensor([11, 7, 9]), torch.tensor([40, 24, 33])
    x = torch.randint(1, 178, (3, 11), generator=g)
    y = 2.0 * torch.randn(3, 80, 40, generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
        y[i, :, y_lengths[i] :] = 0.0  # as the collate pads
    return {"x": x, "x_lengths": x_lengths, "y": y, "y_lengths": y_lengths, "spks": torch.tensor([0, 5, 15])}


def step0(model, batch: dict, **extra) -> dict:
    """Train-mode losses, every gradient and the RNG state after one forward + backward (global seed 5)."""
    model.train()
    torch.manual_seed(5)
    dur, prior, diff, _ = model(**batch, **extra)
    (dur + prior + diff).backward()
    return {
        "losses": [dur.detach(), prior.detach(), diff.detach()],
        "grads": dict(sorted((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)),
        "rng": torch.get_rng_state(),
    }


def step0_sha(obs: dict) -> str:
    named = [(f"loss{i}", v) for i, v in enumerate(obs["losses"])] + sorted(obs["grads"].items())
    return _sha([fingerprint(named).encode(), obs["rng"].numpy().tobytes()])


def observe_step0() -> str:
    _, _, model, _ = build("round1_spk")
    return step0_sha(step0(model, ragged_batch()))


def observe_r1spk_inference(root: Path) -> dict:
    """The tiny R1-spk export (tests/test_backend.make_export) and one MatchaBackend mel from it."""
    import numpy as np
    from test_backend import SAMPLING, make_export

    from matcha.backend import MatchaBackend
    from ro_tts_infer.contracts import SynthItem

    path = make_export(root, "round1_spk")
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    b = MatchaBackend()
    b.load(path, device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[1]
    (out,) = b.synthesise([SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker=code)], SAMPLING)
    mel = np.ascontiguousarray(out.mel)
    return {"weights": fingerprint(weights.items()), "mel": _sha([str(mel.shape).encode(), mel.tobytes()])}


@pytest.mark.parametrize("arm", ARMS)
def test_existing_arm_unchanged(arm):
    assert observe(arm) == {k: EXPECTED[k][arm] for k in ("state", "rng", "config", "identity")}


def test_round1_spk_step0_unchanged():
    assert observe_step0() == EXPECTED["step0_round1_spk"]


@needs_manifest
def test_round1_spk_export_and_backend_mel_unchanged(tmp_path):
    assert observe_r1spk_inference(tmp_path) == EXPECTED["r1spk_inference"]


if __name__ == "__main__":
    import tempfile

    obs = {arm: observe(arm) for arm in ARMS}
    out = {k: {arm: obs[arm][k] for arm in ARMS} for k in ("state", "rng", "config", "identity")}
    out["step0_round1_spk"] = observe_step0()
    if VAL.exists():
        with tempfile.TemporaryDirectory() as tmp:
            out["r1spk_inference"] = observe_r1spk_inference(Path(tmp))
    print(json.dumps(out, indent=1))
