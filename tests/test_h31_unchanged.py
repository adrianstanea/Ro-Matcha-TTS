"""H3.1 gate P1, "nothing changes at dim 0": pre-registered before the word-feature code was written.

CRITERIA (fixed in this file, and the expected values computed from the **pre-change** code, Ro-Matcha-TTS
``contract/h31-features`` = ``7613dfe``, in ``bogdan/ro-tts-matcha:latest`` on staria, CPU; run this file as a
script to print the values of the current code):

- For every existing arm (round1, round1_marks, round2_s2, round1_spk with a 16-speaker map), after
  ``accelerate.utils.set_seed(1)`` the model the adapter builds has the same ``state_dict`` (names, order,
  dtypes, shapes, bytes), the global CPU RNG is in the same state afterwards (no extra draws), and the resolved
  config (``MatchaRunConfig.model_dump``, which feeds the run identity, the resolved-config artifact and the
  export's ``config``) is the same JSON. ``tests/test_default_arms_unchanged.py`` is kept unchanged as well.
- Spelling ``model.word_features.dim=0`` explicitly changes none of the above.
- Step 0 of round1_spk (full size, train mode, a fixed ragged batch of 3, global seed 5 before the forward):
  the three losses, every parameter gradient after ``backward`` of their sum, and the RNG state afterwards are
  the same bytes as before the change.

round2_s2 RE-CAPTURED (research/26 §3.1, contract/exit-codes): S2 is R1-spk plus factorised stress ids, so it now
builds with the 16-speaker map (as round1_spk does here) and resolves to data.n_spks 16 with the "spk" tag. Its
state, rng and config values change by design and were re-captured from this code in bogdan/ro-tts-matcha:latest;
every other value (round1, round1_marks, round1_spk, step0_round1_spk) is unchanged.

round2_s2 RE-CAPTURED again (research/26 A15 b, contract/a4prime): model.n_stress 3 -> 4 (0 unstressed, 1 primary,
2 secondary, 3 unknown). Its state, rng and config values change by design and were re-captured from this code in
bogdan/ro-tts-matcha:latest (ee1707dac48a) on staria, CPU; every other value is unchanged.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = 1
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
ARMS = ("round1", "round1_marks", "round2_s2", "round1_spk")
EXPECTED = {  # computed from 7613dfe in bogdan/ro-tts-matcha:latest, 2026-12-04 (see the module docstring)
    "state": {  # = test_default_arms_unchanged.py's values (round1 at 03f58b2; round2_s2 re-captured there too)
        "round1": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "round1_marks": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        # re-captured for A15 (4 stress rows); df99ded1... with 3 rows, f4b68aed... single-speaker
        "round2_s2": "d1d0078be191f54c8a90d586eba68f15ab6254fe08454da4c4163fd274e3c56e",
        "round1_spk": "521ef5c3aa5937aa2b9e75f54cc64cb53840977275d0895362bf87565efedcd8",
    },
    "rng": {
        "round1": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "round1_marks": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        # re-captured for A15; 0c1990f9... with 3 rows, 9684d60d... single-speaker
        "round2_s2": "7dcf43b1eb33a5accb63a40733c0434e0579cdee4551931518cbbaaa0af5fa87",
        "round1_spk": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
    },
    "config": {
        "round1": "a8328f720163238b00af4ff6fc9edfcac95de397f6d749bb90614b81f267584a",
        "round1_marks": "baca3764856d6c9404b911fab72735d5da84d8316746f222d0ba1a328aa4d51c",
        # re-captured for A15 (n_stress 4); e22e28d5... with 3, af28dd7d... single-speaker
        "round2_s2": "7b37deef9101078dec021401e830bf390b837a1589fa04672143bc846b4e4aac",
        "round1_spk": "d80ef7b23d8a9ed165d86138a35cc35e6f9be5d5e325e0664348e099cce7edd6",
    },
    "step0_round1_spk": "f342d0f812661b5cb19db7a8c7a108d53c6e03a0a9151ca675385542d7bde261",
}


def _sha(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def _tensor_bytes(name: str, value: torch.Tensor):
    yield f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode()
    yield value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def fingerprint(named) -> str:
    return _sha(b for name, value in named for b in _tensor_bytes(name, value))


# A4 (research/26, contract/s2-labels; A4′ since A15): round2_s2 must name its stress-label sidecar. It adds one key to the
# resolved config, data.stress_labels, which config_sha leaves out; the expected values are unchanged.
S2_LABELS = {"round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"]}


def cfg(arm: str, *extra: str):
    from hydra import compose, initialize_config_dir

    from matcha.train_engine import load_config

    overrides = [f"experiment={arm}", f"seed={SEED}", *S2_LABELS.get(arm, []), *extra]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=overrides))


def speakers_for(arm: str):
    if arm not in ("round1_spk", "round2_s2"):  # round2_s2 = R1-spk + stress ids (research/26 §3.1)
        return None
    from ro_tts_data.speakers import SpeakerMap

    return SpeakerMap.build(SPEAKERS, n_spks=16, val_speakers=SPEAKERS[:3])


def build(arm: str, *extra: str):
    from accelerate.utils import set_seed

    from matcha.adapter import MatchaAdapter

    c = cfg(arm, *extra)
    set_seed(c.seed)
    model = MatchaAdapter(c, speakers=speakers_for(arm)).build_model()
    return c, model, torch.get_rng_state()


def config_sha(c) -> str:
    dump = c.model_dump(mode="json", by_alias=True)
    dump["data"].pop("stress_labels", None)  # A4's one addition (round2_s2 only; absent elsewhere)
    return hashlib.sha256(json.dumps(dump, sort_keys=True).encode()).hexdigest()


def observe(arm: str, *extra: str) -> dict:
    c, model, rng = build(arm, *extra)
    return {
        "state": fingerprint(model.state_dict().items()),
        "rng": hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
        "config": config_sha(c),
    }


def ragged_batch():
    g = torch.Generator().manual_seed(7)
    x_lengths, y_lengths = torch.tensor([11, 7, 9]), torch.tensor([40, 24, 33])
    x = torch.randint(1, 178, (3, 11), generator=g)
    y = 2.0 * torch.randn(3, 80, 40, generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
        y[i, :, y_lengths[i] :] = 0.0  # as the collate pads
    return {"x": x, "x_lengths": x_lengths, "y": y, "y_lengths": y_lengths, "spks": torch.tensor([0, 5, 15])}


def step0(model, batch, **extra) -> dict:
    """Train-mode losses, every gradient and the RNG state after one forward + backward (global seed 5)."""
    model.train()
    torch.manual_seed(5)
    dur, prior, diff, _ = model(**batch, **extra)
    (dur + prior + diff).backward()
    grads = sorted((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)
    return {
        "losses": [dur.detach(), prior.detach(), diff.detach()],
        "grads": dict(grads),
        "rng": torch.get_rng_state(),
    }


def step0_sha(obs: dict) -> str:
    named = [(f"loss{i}", v) for i, v in enumerate(obs["losses"])] + sorted(obs["grads"].items())
    return _sha([fingerprint(named).encode(), obs["rng"].numpy().tobytes()])


def observe_step0(*extra: str) -> str:
    _, model, _ = build("round1_spk", *extra)
    return step0_sha(step0(model, ragged_batch()))


@pytest.mark.parametrize("arm", ARMS)
def test_existing_arm_unchanged(arm):
    assert observe(arm) == {k: EXPECTED[k][arm] for k in ("state", "rng", "config")}


@pytest.mark.parametrize("arm", ARMS)
def test_explicit_dim_0_changes_nothing(arm):
    assert observe(arm, "model.word_features.dim=0") == observe(arm)


def test_round1_spk_step0_unchanged():
    assert observe_step0() == EXPECTED["step0_round1_spk"]


if __name__ == "__main__":
    obs = {arm: observe(arm) for arm in ARMS}
    out = {k: {arm: obs[arm][k] for arm in ARMS} for k in ("state", "rng", "config")}
    out["step0_round1_spk"] = observe_step0()
    print(json.dumps(out, indent=1))
