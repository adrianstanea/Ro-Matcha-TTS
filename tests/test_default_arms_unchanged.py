"""S5c pre-registered gate: adding the R1-spk arm leaves the default arms untouched.

CRITERION (fixed before the speaker code was written; the expected values were computed from the
pre-change code, Ro-Matcha-TTS ``round1`` ``03f58b2``, in the ``bogdan/ro-tts-matcha`` image): for
every default arm, the model the adapter builds after ``accelerate.utils.set_seed(seed)`` (what the
engine does before ``build_model``) has exactly the same ``state_dict``: the same keys in the same
order, the same dtypes and shapes, and bit-identical initial values. The fingerprint is a sha256 over
(name, dtype, shape, raw bytes) of every entry. The values are specific to the image's torch build
(CPU RNG); run this in that image.

    python tests/test_default_arms_unchanged.py   # prints the fingerprints of the current code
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
ARMS = ("round1", "round1_marks", "round2_s2")
EXPECTED = {  # computed from the pre-change code (see the module docstring)
    "round1": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
    "round1_marks": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
    "round2_s2": "f4b68aededa5b47fd0d2cb36dedfa5fe44473daf7af3f41d41f469c9a7167dee",
}


def fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# A4 (research/26): round2_s2 must name its stress-label sidecar. The model is built without reading it, so any
# sidecar config gives the same initial weights (the expected values are unchanged).
S2_LABELS = {"round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"]}


def build(arm: str) -> torch.nn.Module:
    from accelerate.utils import set_seed
    from hydra import compose, initialize_config_dir

    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import load_config

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(compose("train_engine.yaml", overrides=[f"experiment={arm}", f"seed={SEED}", *S2_LABELS.get(arm, [])]))
    set_seed(cfg.seed)
    return MatchaAdapter(cfg).build_model()


@pytest.mark.parametrize("arm", ARMS)
def test_default_arm_state_dict_unchanged(arm):
    assert fingerprint(build(arm)) == EXPECTED[arm]


if __name__ == "__main__":
    print(json.dumps({arm: fingerprint(build(arm)) for arm in ARMS}, indent=1))
