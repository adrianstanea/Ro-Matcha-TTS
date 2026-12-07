"""SPK x D1 x M1 on the merged fork (d1-m1-spk: spk ba605f5 merged into d1-m1 0862dd0): arms without a cell are refused.

The integrator's ruling for the merged fork: a combination the signed briefs have no cell for fails at config time.
The SPK brief (docs/collab/contract/SPK-brief.md) lists its cells in §2 and says in §3.5 and §5 that there is no
SPK x D1 and no SPK x M1 cell (research/35 §7 has B and C against A only). These criteria were written in the same
commit as the refusals; each refusal was mutation-checked (the commit message lists the mutations and their results).

- **Config refusal.** ``model.spk_enc`` with D1's ``model.duration_predictor``, or with M1's ``model.sfm`` (mode sfm or
  abl), is a ValidationError whose message names the missing cell (``matcha.arm_cells``), whichever arm carries the
  blocks: an SPK arm plus D1's or M1's block, and a D1 or M1 arm plus the SPK blocks.
- **Registry independence.** The config refusal does not rest on the arm registries: with ``SPK_ARMS`` wrongly holding
  a D1 or an M1 arm (so every per-arm check passes), the combined config is still refused, by the cell.
- **Model refusal.** ``MatchaTTS`` built with ``spk_enc`` and ``duration_predictor``, or ``spk_enc`` and ``sfm`` (both
  modes), seeds included as ``MatchaAdapter.build_model`` passes them, raises a ValueError naming the cell. Added after
  REVIEW (collab/review fe92669): ``spk_enc`` with S2's ``n_stress`` > 0, S5's ``dp_stress``, H3.1's word features (no
  cells, SPK brief §3.5) or an ``out_size`` crop is refused at the build too, and so is ``spk_enc`` with one speaker.
- **Registries.** D1_ARMS, M1_ARMS, SPK_ARMS, DP_STRESS_ARMS (S5) and the H3.1 arm are pairwise disjoint, except D1 and
  S5, which share exactly round3_d1_s5 (the signed D1+S5 cell, research/35 §4).
- **Every experiment config.** Every engine experiment under ``configs/experiment`` (a file with a top-level ``arm``)
  validates, and the arm blocks it carries are exactly its signed cell, which is one of: none (R1, R1-marks, R1-spk),
  S2, S5, H3.1, D1, D1+S5, M1 (both modes) or SPK; its registry memberships agree with those blocks. The legacy
  Lightning experiments carry no arm block. This doubles as the over-broad control: no signed arm is refused.
- **Cross-coverage.** Every D1 and M1 arm builds with no SPK part (no ``spk_*`` keys, ``spk_mode`` None); every SPK arm
  builds with no D1 or M1 part (``dur_fm`` and ``sfm`` None, no ``dur_fm.``/``encoder.proj_mu.``/``encoder.proj_sfm.``
  keys, ``proj_w`` without D1's pre-hook). tests/test_spk.py checks this only for the arms of fa95827.
"""

import re
import sys
from itertools import combinations
from pathlib import Path

import pytest
import yaml
from hydra.errors import InstantiationException
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _m1_probe import LABELS  # noqa: E402
from _m1_probe import build as build_arm  # noqa: E402
from _m1_probe import cfg as arm_cfg  # noqa: E402
from matcha import engine_config  # noqa: E402
from matcha.adapter import d1_init_seed, dp_stress_seed, m1_init_seed, spk_init_seed  # noqa: E402
from matcha.arm_cells import (  # noqa: E402
    NO_SPK_CROP,
    NO_SPK_D1_CELL,
    NO_SPK_H31_CELL,
    NO_SPK_M1_CELL,
    NO_SPK_S2_CELL,
    NO_SPK_S5_CELL,
)
from matcha.engine_config import D1_ARMS, DP_STRESS_ARMS, M1_ARMS, SPK_ARMS  # noqa: E402

CACHE = ["data.spk_emb.cache=/store/cache/spk_emb/x/MANIFEST.json", "data.spk_emb.sha256=" + "c" * 64]
SPK_BLOCKS = [
    "+model.spk_enc={mode: enc, encoder: sb_ecapa, emb_dim: 192}",
    "+data.spk_emb={cache: /store/cache/spk_emb/x/MANIFEST.json, sha256: '" + "c" * 64 + "'}",
]
D1_BLOCK = (
    "+model.duration_predictor={name: flow_matching, filter_channels: 256, kernel_size: 3, p_dropout: 0.1, "
    "sigma_min: 1.0e-4, n_timesteps: 10, temperature: 0.667}"
)
SFM_BLOCK = (
    "+model.sfm={{mode: {}, smoothing_layers: 1, head_filter_channels: 256, head_kernel_size: 3, head_p_dropout: 0.1}}"
)
SPK_MODEL = {"mode": "enc", "encoder": "sb_ecapa", "emb_dim": 192}
H31_ARMS = frozenset({"h31_b1"})  # H3.1 B1: the arm with model.word_features.dim > 0 (no registry constant)

# The overrides an arm needs to validate (placeholders: nothing is read): the A4' sidecar, the H3.1 feature cache, the
# speaker-embedding cache. _m1_probe.cfg adds its own EXTRA for the fa95827 arms.
EXTRA = {"round3_d1_s5": [LABELS], **dict.fromkeys(SPK_ARMS, CACHE)}

# Every engine experiment and the arm blocks it carries: its signed cell.
CELLS = {
    "round1": frozenset(),
    "round1_marks": frozenset(),
    "round1_spk": frozenset(),
    "round2_s2": frozenset({"S2"}),
    "round2_s5": frozenset({"S5"}),
    "h31_b1": frozenset({"H3.1"}),
    "round3_d1": frozenset({"D1"}),
    "round3_d1_s5": frozenset({"D1", "S5"}),
    "round3_m1": frozenset({"M1"}),
    "round3_m1_abl": frozenset({"M1"}),
    "round3_spk_enc": frozenset({"SPK"}),
    "round3_spk_fused": frozenset({"SPK"}),
    "round3_spk_enc_cam": frozenset({"SPK"}),
}
SIGNED_CELLS = {
    frozenset(),
    *(frozenset({b}) for b in ("S2", "S5", "H3.1", "D1", "M1", "SPK")),
    frozenset({"D1", "S5"}),
}
REGISTRIES = {
    "D1": D1_ARMS, "M1": frozenset(M1_ARMS), "SPK": frozenset(SPK_ARMS), "S5": DP_STRESS_ARMS, "H3.1": H31_ARMS,
}  # fmt: skip
SHARED = {frozenset({"D1", "S5"}): {"round3_d1_s5"}}  # the signed D1+S5 cell (research/35 §4)
BLOCK_KEYS = ("dp_stress", "duration_predictor", "sfm:", "spk_enc", "spk_emb:", "word_features", "n_stress: 4")
NEW_D1_M1 = ("dur_fm.", "encoder.proj_mu.", "encoder.proj_sfm.")
NEW_SPK = ("spk_ref_table", "spk_proj.", "spk_res")
D1_CELL, M1_CELL = re.escape(NO_SPK_D1_CELL), re.escape(NO_SPK_M1_CELL)


def blocks(c) -> frozenset:
    m = c.model
    on = {
        "S2": m.n_stress > 0,
        "S5": m.dp_stress is not None,
        "H3.1": m.word_features.dim > 0,
        "D1": m.duration_predictor is not None,
        "M1": m.sfm is not None,
        "SPK": m.spk_enc is not None,
    }
    return frozenset(k for k, v in on.items() if v)


def experiments() -> dict[str, dict]:
    files = sorted((ROOT / "configs" / "experiment").glob("*.yaml"))
    return {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) for p in files}


# === config refusals ===============================================================================================


@pytest.mark.parametrize("spk_arm", sorted(SPK_ARMS))
def test_config_spk_arm_refuses_duration_predictor(spk_arm):
    with pytest.raises(ValidationError, match=D1_CELL):
        arm_cfg(spk_arm, *CACHE, D1_BLOCK)


@pytest.mark.parametrize("mode", ["sfm", "abl"])
@pytest.mark.parametrize("spk_arm", sorted(SPK_ARMS))
def test_config_spk_arm_refuses_sfm(spk_arm, mode):
    with pytest.raises(ValidationError, match=re.escape(f"(M1, mode {mode}): {NO_SPK_M1_CELL}")):
        arm_cfg(spk_arm, *CACHE, SFM_BLOCK.format(mode))


@pytest.mark.parametrize("d1_arm", sorted(D1_ARMS))
def test_config_d1_arm_refuses_spk_enc(d1_arm):
    with pytest.raises(ValidationError, match=D1_CELL):
        arm_cfg(d1_arm, *EXTRA.get(d1_arm, []), *SPK_BLOCKS)


@pytest.mark.parametrize("m1_arm", sorted(M1_ARMS))
def test_config_m1_arm_refuses_spk_enc(m1_arm):
    with pytest.raises(ValidationError, match=M1_CELL):
        arm_cfg(m1_arm, *SPK_BLOCKS)


@pytest.mark.parametrize("arm", ["round3_d1", "round3_m1", "round3_m1_abl"])
def test_config_refusal_does_not_rest_on_the_registries(arm, monkeypatch):
    """With SPK_ARMS wrongly holding the D1 or M1 arm, every per-arm check passes; only the cell refusal stops it."""
    monkeypatch.setitem(engine_config.SPK_ARMS, arm, ("enc", "sb_ecapa"))
    with pytest.raises(ValidationError, match=D1_CELL if arm in D1_ARMS else M1_CELL):
        arm_cfg(arm, *SPK_BLOCKS)


# === model refusals ================================================================================================


@pytest.mark.parametrize("base", ["spk", "other"])
@pytest.mark.parametrize("other", ["round3_d1", "round3_m1", "round3_m1_abl"])
def test_model_refuses_spk_with_d1_or_m1(other, base):
    """Both blocks at the model, from the SPK arm's model config plus the other block, or the other arm's plus SPK's."""
    import hydra

    spk = arm_cfg("round3_spk_enc", *CACHE).model.model_dump(by_alias=True)
    oth = arm_cfg(other).model.model_dump(by_alias=True)
    if other in D1_ARMS:
        key, seed, cell = "duration_predictor", d1_init_seed(1), D1_CELL
    else:
        key, seed, cell = "sfm", m1_init_seed(1), M1_CELL
    both = {"n_spks": 16, key: oth[key] | {"seed": seed}, "spk_enc": SPK_MODEL | {"seed": spk_init_seed(1)}}
    with pytest.raises(InstantiationException, match=cell) as refused:
        hydra.utils.instantiate((spk if base == "spk" else oth) | both)
    assert isinstance(refused.value.__cause__, ValueError)


def _spk_model() -> dict:
    """round3_spk_enc's model config with the seed ``MatchaAdapter.build_model`` adds."""
    spk = arm_cfg("round3_spk_enc", *CACHE).model.model_dump(by_alias=True)
    return spk | {"spk_enc": SPK_MODEL | {"seed": spk_init_seed(1)}}


@pytest.mark.parametrize("cell", ["S2", "S5", "H3.1", "crop"])
def test_model_refuses_spk_with_s2_s5_h31_or_a_crop(cell):
    """REVIEW collab/review fe92669: SPK brief §3.5's other refusals hold at the model build too, not only in the
    config. The SPK arm's model config plus one block of another arm (S2's ``n_stress`` 4, S5's ``dp_stress`` with its
    derived seed, H3.1's ``word_features``) or a decoder crop; the message names the missing cell (the crop: the
    brief's rule). Mutation: each refusal removed in turn."""
    import hydra

    if cell == "S2":
        extra, msg = {"n_stress": 4}, NO_SPK_S2_CELL
    elif cell == "S5":
        dp = arm_cfg("round2_s5").model.model_dump(by_alias=True)["dp_stress"]
        extra, msg = {"dp_stress": dp | {"seed": dp_stress_seed(1)}}, NO_SPK_S5_CELL
    elif cell == "H3.1":
        wf = arm_cfg("h31_b1").model.model_dump(by_alias=True)["word_features"]
        extra, msg = {"word_features": wf}, NO_SPK_H31_CELL
    else:
        extra, msg = {"out_size": 172}, NO_SPK_CROP
    with pytest.raises(InstantiationException, match=re.escape(msg)) as refused:
        hydra.utils.instantiate(_spk_model() | extra)
    assert isinstance(refused.value.__cause__, ValueError)


def test_model_refuses_spk_with_one_speaker():
    """REVIEW collab/review fe92669: the build-time ``n_spks <= 1`` refusal of ``spk_enc``. Mutation: the check removed
    (a one-row table would then build)."""
    import hydra

    with pytest.raises(InstantiationException, match=re.escape("spk_enc needs speaker ids (n_spks > 1)")) as refused:
        hydra.utils.instantiate(_spk_model() | {"n_spks": 1})
    assert isinstance(refused.value.__cause__, ValueError)


# === registries and every experiment config ========================================================================


def test_registries_are_disjoint_but_the_signed_d1_s5_cell():
    assert {"round3_d1_s5"} == D1_ARMS & DP_STRESS_ARMS
    for (a, ra), (b, rb) in combinations(REGISTRIES.items(), 2):
        assert ra & rb == SHARED.get(frozenset({a, b}), set()), (a, b, ra & rb)


def test_every_engine_experiment_is_one_signed_cell():
    exps = experiments()
    engine = {stem: e for stem, e in exps.items() if "arm" in e}
    assert set(engine) == set(CELLS)  # no experiment missed, none unknown
    for stem in sorted(engine):
        c = arm_cfg(stem, *EXTRA.get(stem, []))
        assert c.arm == stem
        got = blocks(c)
        assert got == CELLS[stem], (stem, got)
        assert got in SIGNED_CELLS, (stem, got)
        for name, registry in REGISTRIES.items():
            assert (stem in registry) == (name in got), (stem, name)


def test_legacy_experiments_carry_no_arm_block():
    legacy = [stem for stem, e in experiments().items() if "arm" not in e]
    assert len(legacy) >= 10, legacy
    for stem in legacy:
        text = (ROOT / "configs" / "experiment" / f"{stem}.yaml").read_text(encoding="utf-8")
        assert not [k for k in BLOCK_KEYS if k in text], stem


# === cross-coverage ================================================================================================


@pytest.mark.parametrize("arm", ["round3_d1", "round3_d1_s5", "round3_m1", "round3_m1_abl"])
def test_d1_and_m1_arms_have_no_spk_part(arm):
    c, model, _ = build_arm(arm, *EXTRA.get(arm, []))
    dump = c.model_dump(mode="json", by_alias=True)
    assert "spk_enc" not in dump["model"] and "spk_emb" not in dump["data"]
    assert c.model.spk_enc is None and model.spk_mode is None
    assert not [k for k in model.state_dict() if k.startswith(NEW_SPK)]


@pytest.mark.parametrize("arm", sorted(SPK_ARMS))
def test_spk_arms_have_no_d1_or_m1_part(arm):
    import hydra

    c = arm_cfg(arm, *CACHE)
    dump = c.model_dump(mode="json", by_alias=True)["model"]
    assert "duration_predictor" not in dump and "sfm" not in dump
    model = hydra.utils.instantiate(c.model.model_dump(by_alias=True) | {"spk_enc": dump["spk_enc"] | {"seed": 1}})
    assert model.spk_mode == SPK_ARMS[arm][0]
    assert model.dur_fm is None and model.sfm is None
    assert model.encoder.smoothing_layers == 0 and model.encoder.proj_mu is None and model.encoder.proj_sfm is None
    assert not model.encoder.proj_w._forward_pre_hooks
    assert not [k for k in model.state_dict() if k.startswith(NEW_D1_M1)]
