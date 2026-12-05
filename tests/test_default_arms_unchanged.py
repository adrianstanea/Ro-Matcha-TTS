"""S5c pre-registered gate: adding the R1-spk arm leaves the default arms untouched.

CRITERION (fixed before the speaker code was written; the expected values were computed from the
pre-change code, Ro-Matcha-TTS ``round1`` ``03f58b2``, in the ``bogdan/ro-tts-matcha`` image): for
every default arm, the model the adapter builds after ``accelerate.utils.set_seed(seed)`` (what the
engine does before ``build_model``) has exactly the same ``state_dict``: the same keys in the same
order, the same dtypes and shapes, and bit-identical initial values. The fingerprint is a sha256 over
(name, dtype, shape, raw bytes) of every entry. The values are specific to the image's torch build
(CPU RNG); run this in that image.

    python tests/test_default_arms_unchanged.py   # prints the fingerprints of the current code

round2_s2 RE-CAPTURED (research/26 §3.1, contract/exit-codes): S2 is the H2.1 treatment "R1-spk plus a
stress-id embedding table", so round2_s2 now builds the 16-row speaker embedding of round1_spk plus the stress
table. Its fingerprint changes by design; it was re-captured from this code in the bogdan/ro-tts-matcha image.
The round1 and round1_marks values are unchanged; round1_spk (built with a 16-speaker map) is pinned here too,
with the value computed at the previous pin (Ro-Matcha-TTS d1f4b5b), where round2_s2 was single-speaker.

round2_s2 RE-CAPTURED again (research/26 A15 b, contract/a4prime): the stress table has 4 rows (0 unstressed,
1 primary, 2 secondary, 3 unknown), so round2_s2's fingerprint changes by design (the zero-initialised table still
draws its default normal init first, so later parameters move too). Re-captured from this code in
bogdan/ro-tts-matcha:latest (ee1707dac48a) on staria, CPU; round1, round1_marks and round1_spk are unchanged.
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
ARMS = ("round1", "round1_marks", "round2_s2", "round1_spk")
EXPECTED = {  # computed from the pre-change code (see the module docstring)
    "round1": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
    "round1_marks": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
    # re-captured for A15 (4 stress rows); df99ded1... with 3 rows, f4b68aed... while S2 was single-speaker
    "round2_s2": "d1d0078be191f54c8a90d586eba68f15ab6254fe08454da4c4163fd274e3c56e",
    # the same value as tests/test_h31_unchanged.py, also at d1f4b5b
    "round1_spk": "521ef5c3aa5937aa2b9e75f54cc64cb53840977275d0895362bf87565efedcd8",
}
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))  # the speaker arms build with a 16-speaker map


def fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# A4 and A15 (research/26): round2_s2 must name its A4′ stress-label sidecar. The model is built without reading
# it, so any sidecar config gives the same initial weights.
S2_LABELS = {"round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"]}


def build(arm: str) -> torch.nn.Module:
    from accelerate.utils import set_seed
    from hydra import compose, initialize_config_dir

    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import load_config
    from ro_tts_data.speakers import SpeakerMap

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(compose("train_engine.yaml", overrides=[f"experiment={arm}", f"seed={SEED}", *S2_LABELS.get(arm, [])]))
    speakers = SpeakerMap.build(SPEAKERS, n_spks=cfg.model.n_spks) if cfg.model.n_spks > 1 else None
    set_seed(cfg.seed)
    return MatchaAdapter(cfg, speakers=speakers).build_model()


@pytest.mark.parametrize("arm", ARMS)
def test_default_arm_state_dict_unchanged(arm):
    assert fingerprint(build(arm)) == EXPECTED[arm]


if __name__ == "__main__":
    print(json.dumps({arm: fingerprint(build(arm)) for arm in ARMS}, indent=1))
