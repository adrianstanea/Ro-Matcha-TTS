"""D1 x M1 on the merged fork (d1-h31p4 d4fe029 + contract/m1 c162781): two separate arms, never both.

CRITERIA (fixed before the code that makes them pass):

- **Registries.** The merged arm registries hold both sides' arms: ``SPEAKER_ARMS`` has round3_d1, round3_d1_s5,
  round3_m1 and round3_m1_abl; ``DP_STRESS_ARMS`` is {round2_s5, round3_d1_s5}; ``D1_ARMS`` and ``M1_ARMS`` are
  disjoint.
- **Config refusal.** A D1 arm with an ``sfm`` block and an M1 arm with a ``duration_predictor`` block are refused at
  validation, each naming the block it takes no part of.
- **Model refusal.** ``MatchaTTS`` built with both ``duration_predictor`` and ``sfm`` (seeds included, as
  ``MatchaAdapter.build_model`` would pass them) raises a ValueError that says D1 and M1 are separate arms, for both M1
  modes. This is the one refusal the merge adds; neither side had it, because neither knew the other's flag.
- **Cross-coverage.** Every D1 arm builds with no SFM part (``sfm`` None, encoder ``smoothing_layers`` 0, no
  ``encoder.proj_mu.``/``encoder.proj_sfm.`` keys); every M1 arm builds with no D1 part (``dur_fm`` None, no
  ``dur_fm.`` keys, ``proj_w`` without the D1 pre-hook). tests/test_d1.py and tests/test_m1.py check this only for the
  arms of fa95827, which the other side's arms are not.
"""

import sys
from pathlib import Path

import pytest
from hydra.errors import InstantiationException
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _m1_probe import LABELS  # noqa: E402
from _m1_probe import build as build_arm  # noqa: E402
from _m1_probe import cfg as arm_cfg  # noqa: E402
from matcha.adapter import d1_init_seed, m1_init_seed  # noqa: E402
from matcha.engine_config import D1_ARMS, DP_STRESS_ARMS, M1_ARMS, SPEAKER_ARMS  # noqa: E402

D1_EXTRA = {"round3_d1": [], "round3_d1_s5": [LABELS]}  # D1+S5 needs the A4' sidecar, as round2_s5
M1_MODES = {"round3_m1": "sfm", "round3_m1_abl": "abl"}
SFM_BLOCK = "{mode: sfm, smoothing_layers: 1, head_filter_channels: 256, head_kernel_size: 3, head_p_dropout: 0.1}"
D1_BLOCK = (
    "{name: flow_matching, filter_channels: 256, kernel_size: 3, p_dropout: 0.1, sigma_min: 1.0e-4, n_timesteps: 10, "
    "temperature: 0.667}"
)
NEW_M1 = ("encoder.proj_mu.", "encoder.proj_sfm.")


def test_registries_hold_both_sides_arms():
    assert {"round3_d1", "round3_d1_s5", "round3_m1", "round3_m1_abl"} <= SPEAKER_ARMS
    assert frozenset({"round2_s5", "round3_d1_s5"}) == DP_STRESS_ARMS
    assert frozenset({"round3_d1", "round3_d1_s5"}) == D1_ARMS
    assert M1_MODES == M1_ARMS
    assert not D1_ARMS & set(M1_ARMS)


@pytest.mark.parametrize("arm", list(D1_EXTRA))
def test_config_d1_arm_refuses_sfm(arm):
    with pytest.raises(ValidationError, match=f"arm {arm} takes no model.sfm"):
        arm_cfg(arm, *D1_EXTRA[arm], f"+model.sfm={SFM_BLOCK}")


@pytest.mark.parametrize("arm", list(M1_MODES))
def test_config_m1_arm_refuses_duration_predictor(arm):
    with pytest.raises(ValidationError, match=f"arm {arm} takes no model.duration_predictor"):
        arm_cfg(arm, f"+model.duration_predictor={D1_BLOCK}")


@pytest.mark.parametrize("m1_arm", list(M1_MODES))
@pytest.mark.parametrize("base", ["d1", "m1"])
def test_model_refuses_d1_with_m1(m1_arm, base):
    """Both blocks at the model, from the D1 arm's model config plus M1's block, or the M1 arm's plus D1's."""
    import hydra

    d1 = arm_cfg("round3_d1").model.model_dump(by_alias=True)
    m1 = arm_cfg(m1_arm).model.model_dump(by_alias=True)
    dp = d1["duration_predictor"] | {"seed": d1_init_seed(1)}
    sfm = m1["sfm"] | {"seed": m1_init_seed(1)}
    model_cfg = (d1 if base == "d1" else m1) | {"n_spks": 16, "duration_predictor": dp, "sfm": sfm}
    with pytest.raises(InstantiationException, match="separate arms") as refused:
        hydra.utils.instantiate(model_cfg)
    assert isinstance(refused.value.__cause__, ValueError)


@pytest.mark.parametrize("arm", list(D1_EXTRA))
def test_d1_arms_have_no_sfm(arm):
    c, model, _ = build_arm(arm, *D1_EXTRA[arm])
    assert "sfm" not in c.model_dump(mode="json", by_alias=True)["model"]
    assert c.model.sfm is None and model.sfm is None and model.dur_fm is not None
    assert model.encoder.smoothing_layers == 0 and model.encoder.proj_mu is None and model.encoder.proj_sfm is None
    assert not any(k.startswith(NEW_M1) for k in model.state_dict())


@pytest.mark.parametrize("arm", list(M1_MODES))
def test_m1_arms_have_no_duration_predictor(arm):
    c, model, _ = build_arm(arm)
    assert "duration_predictor" not in c.model_dump(mode="json", by_alias=True)["model"]
    assert c.model.duration_predictor is None and model.dur_fm is None and model.sfm == M1_MODES[arm]
    assert not any(k.startswith("dur_fm.") for k in model.state_dict())
    assert not model.encoder.proj_w._forward_pre_hooks  # proj_w is live off D1
