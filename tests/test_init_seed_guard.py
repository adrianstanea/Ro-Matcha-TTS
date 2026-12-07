"""The ``engine.init_seed`` guard of the arms with a derived init seed (THESIS research/35 §7.4, collab/thesis).

S5 (``dp_stress_seed``), D1 (``d1_init_seed``), M1 (``m1_init_seed``) and SPK (``spk_init_seed``) draw their new
modules' init from a seed derived from the run seed, which ignores ``engine.init_seed`` (that seeds every other
weight). The ruling: refuse such an arm at config time when ``engine.init_seed`` is set and differs from the run seed;
change no derivation. Config-only tests (Hydra compose + ``MatchaRunConfig``; no data, model or GPU).

CRITERIA (fixed before the guard was run):

- **Refused**, per arm family, with a message naming ``engine.init_seed``, the arm's derived seed and research/35 §7.4:
  ``engine.init_seed`` = seed + 2 on round2_s5 (S5), round3_d1 and round3_d1_s5 (D1), round3_m1 and round3_m1_abl
  (M1), round3_spk_enc, round3_spk_fused and round3_spk_enc_cam (SPK).
- **Accepted** (controls): the same arms with ``engine.init_seed`` unset, or equal to the run seed; and the arms
  without a derived seed (round1, round1_spk, round2_s2, h31_b1) with ``engine.init_seed`` = seed + 2, which keep
  their split init seed.

Mutations (each must turn a named test red): the refusal removed (``test_refused``); the refusal made unconditional on
the arm (``test_arms_without_a_derived_seed_keep_init_seed``); an equal init_seed refused
(``test_accepted_when_unset_or_equal``); one family's block dropped from the guard (that family's ``test_refused``).
"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _spk_probe import EXTRA  # noqa: E402  (the S2/S5 sidecar and H3.1 feature overrides of the D0 probe)

SEED = 3
SPK_EMB = ["data.spk_emb.cache=/store/cache/spk_emb/x/MANIFEST.json", "data.spk_emb.sha256=" + "c" * 64]
DERIVED = {
    "round2_s5": "S5",
    "round3_d1": "D1",
    "round3_d1_s5": "D1",
    "round3_m1": "M1",
    "round3_m1_abl": "M1",
    "round3_spk_enc": "SPK",
    "round3_spk_fused": "SPK",
    "round3_spk_enc_cam": "SPK",
}
NOT_DERIVED = ("round1", "round1_spk", "round2_s2", "h31_b1")
OVERRIDES = dict(EXTRA) | {"round3_d1_s5": EXTRA["round2_s5"]} | {a: SPK_EMB for a, f in DERIVED.items() if f == "SPK"}


def compose(arm: str, init_seed: int | None):
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from matcha.train_engine import load_config

    extra = [] if init_seed is None else [f"++engine.init_seed={init_seed}"]
    overrides = [f"experiment={arm}", f"seed={SEED}", *OVERRIDES.get(arm, []), *extra]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(hydra_compose("train_engine.yaml", overrides=overrides))


@pytest.mark.parametrize("arm", list(DERIVED), ids=[f"{f}-{a}" for a, f in DERIVED.items()])
def test_refused(arm):
    with pytest.raises(ValidationError) as err:
        compose(arm, SEED + 2)
    msg = str(err.value)
    assert f"engine.init_seed={SEED + 2} differs from the run seed {SEED}" in msg
    assert "research/35 §7.4" in msg and f"({DERIVED[arm]}, " in msg


@pytest.mark.parametrize("arm", list(DERIVED), ids=[f"{f}-{a}" for a, f in DERIVED.items()])
def test_accepted_when_unset_or_equal(arm):
    unset, equal = compose(arm, None), compose(arm, SEED)
    assert unset.engine.init_seed is None and equal.engine.init_seed == SEED
    assert unset.engine.effective_init_seed == equal.engine.effective_init_seed == SEED


@pytest.mark.parametrize("arm", NOT_DERIVED)
def test_arms_without_a_derived_seed_keep_init_seed(arm):
    c = compose(arm, SEED + 2)
    assert c.engine.init_seed == SEED + 2 and c.engine.effective_init_seed == SEED + 2
