"""S5c pre-registered gate, CPU and data-free part: the R1-spk speaker map, its config rules and the
mean-row adaptation init (research/collab/orch-a/10, "Adaptation protocol").

CRITERIA (fixed before the speaker code was written):

- Speaker map: the ids are the positions of the sorted unique training speakers; an unknown
  validation speaker, an ``n_spks`` that differs from the map length, an unsorted or duplicated
  speaker list, or an adaptation speaker already in the base map is refused. The map's sha256 changes
  whenever any speaker or id changes. A resume whose adapter state holds another map is refused.
- Config: ``experiment=round1_spk`` composes to n_spks 16 (data, model and encoder params agree),
  spk_emb_dim 64 (the upstream default), stress none, and model, data and engine settings otherwise
  equal to round1 (500k steps, eager, fp16). Every other arm refuses n_spks > 1, round1_spk refuses
  n_spks = 1, and inconsistent n_spks across data/model/encoder are refused.
- Mean-row adaptation, at step 0: the speaker embedding has 17 rows; rows 0-15 and every other tensor
  equal the base checkpoint bit for bit; row 16 equals the mean of base rows 0-15 bit for bit.
- ``init_from`` refuses a base from the wrong arm in both directions.
- S2 (research/26 §3.1, added with contract/exit-codes): ``experiment=round2_s2`` is R1-spk plus factorised stress
  ids, so it composes to n_spks 16 (data, model, encoder params) and differs from round1_spk only in the stress
  keys (stress_mode factorised, n_stress 4, the A4′ sidecar), the arm, round (MLflow experiment round2-matcha), run
  name and tags, and what derives from them; it refuses n_spks = 1. This replaces the earlier rule "round2_s2
  refuses n_spks > 1" (S2 was single-speaker, contradicting research/26 §3.1). An S2 adaptation is an R1-spk
  adaptation: 17 rows, the mean row, every other tensor (the stress table included) the base's.
"""

import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from ro_tts_data.speakers import SpeakerMap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.adapter import MatchaAdapter  # noqa: E402
from matcha.train_engine import load_config, speaker_map  # noqa: E402

SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
# A4 and A15 (research/26): round2_s2 must name its A4′ stress-label sidecar; the model is built without reading it
S2_LABELS = "data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"


def smap(speakers=SPEAKERS, n_spks=16, val=SPEAKERS[:3], adapt=None):
    return SpeakerMap.build(speakers, n_spks=n_spks, val_speakers=val, adapt_speaker=adapt)


def cfg(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=list(overrides)))


def test_ids_are_sorted_positions():
    m = SpeakerMap.build(reversed(SPEAKERS + SPEAKERS), n_spks=16, val_speakers=SPEAKERS)
    assert m.speakers == SPEAKERS and m.index == {s: i for i, s in enumerate(SPEAKERS)}
    assert m.n_rows == 16 and len(m.sha256) == 64


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"val": ("s00", "zz")}, "not in the speaker map"),
        ({"n_spks": 15}, "n_spks"),
        ({"n_spks": 17}, "n_spks"),
        ({"adapt": "s03"}, "already in the base map"),
    ],
)
def test_bad_maps_are_refused(kwargs, message):
    with pytest.raises(ValidationError, match=message):
        smap(**kwargs)


def test_stored_maps_must_be_sorted_and_unique():
    with pytest.raises(ValidationError, match="sorted and unique"):
        SpeakerMap(speakers=("b", "a"))
    with pytest.raises(ValidationError, match="sorted and unique"):
        SpeakerMap(speakers=("a", "a"))


def test_sha_changes_with_the_map():
    shas = {
        smap().sha256,
        smap(speakers=(*SPEAKERS[:15], "t15")).sha256,
        smap(adapt="bas").sha256,
        smap(adapt="sgs").sha256,
    }
    assert len(shas) == 4 and smap().sha256 == smap().sha256
    assert smap(adapt="bas").index["bas"] == 16 and smap(adapt="bas").n_rows == 17


def test_round1_spk_config():
    spk, ref = cfg("experiment=round1_spk", "seed=2"), cfg("experiment=round1", "seed=2")
    assert spk.arm == "round1_spk" and spk.round == "round1" and not spk.compile
    assert spk.data.n_spks == spk.model.n_spks == spk.model.encoder.encoder_params.n_spks == 16
    assert spk.model.spk_emb_dim == spk.model.encoder.encoder_params.spk_emb_dim == 64
    assert spk.data.model_dump(exclude={"n_spks"}) == ref.data.model_dump(exclude={"n_spks"})
    drop = {"n_spks": True, "encoder": {"encoder_params": {"n_spks"}}}
    assert spk.model.model_dump(exclude=drop) == ref.model.model_dump(exclude=drop)
    se, re_ = spk.engine.model_dump(), ref.engine.model_dump()
    for k in ("run_dir", "run_uid", "run_name"):
        assert "round1-spk" in se.pop(k) and "round1-baseline" in re_.pop(k)
    assert se == re_ and spk.engine.max_steps == 500_000 and spk.engine.mixed_precision == "fp16"


def test_round2_s2_is_round1_spk_plus_stress_ids():  # research/26 §3.1
    s2, spk = cfg("experiment=round2_s2", "seed=2", S2_LABELS), cfg("experiment=round1_spk", "seed=2")
    assert s2.arm == "round2_s2" and s2.round == "round2" and not s2.compile
    assert s2.data.n_spks == s2.model.n_spks == s2.model.encoder.encoder_params.n_spks == 16
    assert s2.model.spk_emb_dim == 64 and (s2.data.stress_mode, s2.model.n_stress) == ("factorised", 4)
    a, b = s2.model_dump(mode="json", by_alias=True), spk.model_dump(mode="json", by_alias=True)
    assert a["data"].pop("stress_labels") == {"sidecar": "/store/stress/labels.jsonl", "sha256": "0" * 64}
    assert (a["data"].pop("stress_mode"), b["data"].pop("stress_mode")) == ("factorised", "none")
    assert (a["model"].pop("n_stress"), b["model"].pop("n_stress")) == (4, 0)
    for key, (va, vb) in {
        "arm": ("round2_s2", "round1_spk"), "round": ("round2", "round1"), "run_name": ("round2-s2", "round1-spk"),
        "run_label": ("round2-s2", "round1-spk"),
        "tags": (["swara1", "round2", "s2", "spk"], ["swara1", "round1", "spk"]),
    }.items():  # fmt: skip
        assert (a.pop(key), b.pop(key)) == (va, vb), key
    ae, be = a.pop("engine"), b.pop("engine")
    assert (ae.pop("experiment"), be.pop("experiment")) == ("round2-matcha", "round1-matcha")
    for k in ("run_dir", "run_uid", "run_name"):
        assert "round2-s2" in ae.pop(k) and "round1-spk" in be.pop(k)
    assert a == b and ae == be  # nothing else differs: speakers, model, data, optimiser, engine


def test_s2_mean_row_adaptation_from_an_s2_base(tmp_path):  # research/26 §3.1: S2 adapts as R1-spk does
    torch.manual_seed(0)
    base_adapter = MatchaAdapter(cfg("experiment=round2_s2", S2_LABELS, "model.decoder.num_mid_blocks=1"),
                                 speakers=smap())  # fmt: skip
    base = base_adapter.build_model().state_dict()
    assert base["encoder.stress_emb.weight"].shape[0] == 4 and base["spk_emb.weight"].shape == (16, 64)
    path = tmp_path / "base.pt"
    torch.save({"model": base, "adapter": base_adapter.state_dict()}, path)
    c = cfg("experiment=round2_s2", S2_LABELS, "adapt=bas_10", f"engine.init_from={path}",
            "model.decoder.num_mid_blocks=1")  # fmt: skip
    adapter = MatchaAdapter(c, speakers=smap(adapt="bas"))
    model = adapter.build_model()
    adapter.init_weights(model, torch.load(path, weights_only=True))
    state = model.state_dict()
    assert state.keys() == base.keys()
    rows = state["spk_emb.weight"]
    assert rows.shape == (17, 64) and torch.equal(rows[:16], base["spk_emb.weight"])
    assert torch.equal(rows[16], base["spk_emb.weight"].mean(0))
    assert all(torch.equal(state[k], base[k]) for k in base if k != "spk_emb.weight")  # stress table included
    plain = tmp_path / "plain.pt"
    torch.save({"model": {k: v for k, v in base.items() if k != "spk_emb.weight"}}, plain)
    with pytest.raises(ValueError, match="no speaker map"):  # a single-speaker base is not an S2 base
        speaker_map(cfg("experiment=round2_s2", S2_LABELS, "adapt=bas_10", f"engine.init_from={plain}"))


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["experiment=round1", "data.n_spks=16"], "n_spks"),
        (["experiment=round2_s2", "data.n_spks=1", S2_LABELS], "n_spks"),
        (["experiment=round1_spk", "data.n_spks=1"], "n_spks"),
        (["experiment=round1_spk", "model.n_spks=15"], "n_spks"),
        (["experiment=round1_spk", "model.encoder.encoder_params.n_spks=15"], "n_spks"),
    ],
)
def test_arm_and_n_spks_must_agree(overrides, message):
    with pytest.raises(ValidationError, match=message):
        cfg(*overrides)


def _base_checkpoint(tmp_path):
    torch.manual_seed(0)
    adapter = MatchaAdapter(cfg("experiment=round1_spk", "model.decoder.num_mid_blocks=1"), speakers=smap())
    model = adapter.build_model()
    path = tmp_path / "base.pt"
    torch.save({"model": model.state_dict(), "adapter": adapter.state_dict()}, path)
    return path, model.state_dict()


def test_mean_row_adaptation_init(tmp_path):
    path, base = _base_checkpoint(tmp_path)
    c = cfg("experiment=round1_spk", "adapt=bas_10", f"engine.init_from={path}", "model.decoder.num_mid_blocks=1")
    adapter = MatchaAdapter(c, speakers=smap(adapt="bas"))
    base_state = torch.load(path, weights_only=True)
    adapter.check_init(base_state)  # the engine's init_from hooks (M0-M1): check, then load
    model = adapter.build_model()
    adapter.init_weights(model, base_state)
    state = model.state_dict()
    assert state.keys() == base.keys()
    rows, base_rows = state["spk_emb.weight"], base["spk_emb.weight"]
    assert rows.shape == (17, 64) and base_rows.shape == (16, 64)
    assert torch.equal(rows[:16], base_rows) and torch.equal(rows[16], base_rows.mean(0))
    assert all(torch.equal(state[k], base[k]) for k in base if k != "spk_emb.weight")


def test_resume_refuses_another_map():
    c = cfg("experiment=round1_spk", "model.decoder.num_mid_blocks=1")
    adapter = MatchaAdapter(c, speakers=smap())
    adapter.load_state_dict(adapter.state_dict())
    other = MatchaAdapter(c, speakers=smap(speakers=(*SPEAKERS[:15], "t15")))
    with pytest.raises(RuntimeError, match="speaker map changed"):
        adapter.load_state_dict(other.state_dict())
    assert MatchaAdapter(cfg("experiment=round1")).state_dict() == {}  # default arms' checkpoints unchanged


def test_init_from_refuses_the_wrong_arm(tmp_path):
    path, base = _base_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="speaker map"):
        speaker_map(cfg("experiment=round1", "adapt=bas_10", f"engine.init_from={path}"))
    plain = tmp_path / "plain.pt"
    torch.save({"model": {k: v for k, v in base.items() if k != "spk_emb.weight"}}, plain)
    with pytest.raises(ValueError, match="no speaker map"):
        speaker_map(cfg("experiment=round1_spk", "adapt=bas_10", f"engine.init_from={plain}"))


def test_adaptation_may_validate_on_its_own_speaker():  # added after code review (S5c)
    assert smap(val=(*SPEAKERS, "bas"), adapt="bas").index["bas"] == 16
    with pytest.raises(ValidationError, match="not in the speaker map"):
        smap(val=("bas",))
