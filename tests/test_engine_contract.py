"""M0-M1 Part C for Matcha (docs/collab/contract/M0-M1-engine-brief.md in the dissertation repo).

CRITERIA (fixed before the first run):

- Config (unify-keys, 2026-12-04): ``engine.init_from`` and ``engine.export_steps`` are the only spelling (the
  top-level keys are gone, so ``init_from=`` is refused); the adaptation sets default ``engine.export_steps``
  to 120/400/1000/4000; ``engine.init_from`` is set exactly when ``adapt`` is; every run-level override the
  evaluation lane uses (the same keys as Grad-TTS) applies without ``+``, ``engine.init_from_sha256`` included.
- ``export_state()``: the default arms carry ``n_spks: 1`` and no speaker keys; a speaker arm carries
  ``SpeakerMap.export_state()`` (adaptation: the adaptation speaker as the last id, ``n_spks`` = rows);
  every arm carries ``frontend`` {name, version, stress_mode}, ``mel_contract_sha256 == CONTRACT_V1.sha256``
  and ``mel_normalisation`` = MelNormalisation(kind="mean_std") with the run's data statistics, as plain
  types (``torch.load(weights_only=True)`` round trip), and no key the engine reserves.
- S2 (contract/exit-codes, research/26 §3.1): round2_s2 is a speaker arm (R1-spk plus stress ids), so its export
  state is the speaker arm's with ``stress_mode`` factorised, and the n_stress refusal below uses an S2
  adaptation with a speaker map (a round1_spk base, which has no ``stress_emb``).
- ``check_init`` refuses, before anything is pinned: a base that records another arm, an adaptation used
  as a base, a base of another speaker map, the wrong speaker-map presence, and weights that don't load
  strictly into the arm's model (n_stress). A matching base passes.
- Engine run (needs the round1 manifest): a fresh run writes ``run_dir/config.json`` (the resolved config,
  equal to the validated run config) and an export at the final step whose top level carries the
  adapter's export state and the resolved config.
"""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from ro_tts_data.mel_contract import CONTRACT_V1
from ro_tts_data.speakers import SpeakerMap
from ro_tts_frontend import FRONTEND_VERSION
from ro_tts_train.engine import EXPORT_KEYS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.adapter import MatchaAdapter  # noqa: E402
from matcha.train_engine import load_config  # noqa: E402

VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
SMALL = "model.decoder.num_mid_blocks=1"


def cfg(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=list(overrides)))


def smap(adapt=None):
    return SpeakerMap.build(SPEAKERS, n_spks=16, adapt_speaker=adapt)


def roundtrip(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=True)


def test_engine_init_from_and_export_steps_are_the_only_spelling(tmp_path):
    from hydra.errors import ConfigCompositionException

    c = cfg("experiment=round1", "adapt=bas_10", f"engine.init_from={tmp_path / 'base.pt'}")
    assert c.engine.init_from == str(tmp_path / "base.pt") and c.engine.init_from_sha256 is None
    assert c.engine.export_steps == (120, 400, 1000, 4000)
    base = cfg("experiment=round1")
    assert base.engine.init_from is None and base.engine.export_steps == ()
    assert cfg("experiment=round1", "engine.export_steps=[5]").engine.export_steps == (5,)
    for old in ("init_from=/a.pt", "export_steps=[5]"):  # the top-level keys are gone
        with pytest.raises(ConfigCompositionException):
            cfg("experiment=round1", "adapt=bas_10", "engine.init_from=/b.pt", old)
    assert {"init_from", "export_steps"}.isdisjoint(type(c).model_fields)


@pytest.mark.parametrize("overrides", [["engine.init_from=/a.pt"], ["adapt=bas_10"]], ids=["no-adapt", "no-init"])
def test_init_from_exactly_with_an_adaptation_set(overrides):
    with pytest.raises(ValidationError, match=r"need engine\.init_from"):
        cfg("experiment=round1", *overrides)


def test_run_level_overrides_need_no_plus(tmp_path):
    """The keys the evaluation lane writes on the command line, spelled as for Grad-TTS."""
    digest = "0123456789abcdef" * 4
    c = cfg(
        "experiment=round1", "seed=7", "adapt=sgs_10", f"engine.run_dir={tmp_path / 'run'}",
        "engine.run_uid=matcha-x-seed7", "engine.max_steps=400", "engine.max_gpu_hours=2.5",
        "engine.export_steps=[120,400]", f"engine.init_from={tmp_path / 'base'}", f"engine.init_from_sha256={digest}",
    )  # fmt: skip
    e = c.engine
    assert (c.seed, e.seed, c.adaptation) == (7, 7, "sgs_10")
    assert (e.run_dir, e.run_uid) == (str(tmp_path / "run"), "matcha-x-seed7")
    assert (e.max_steps, e.max_gpu_hours, e.export_steps) == (400, 2.5, (120, 400))
    assert (e.init_from, e.init_from_sha256) == (str(tmp_path / "base"), digest)
    assert c.engine_config().init_from_sha256 == digest and not c.compile
    with pytest.raises(ValidationError, match="init_from_sha256"):
        cfg("experiment=round1", "adapt=sgs_10", "engine.init_from=/a.pt", "engine.init_from_sha256=abc")


# round2_s2 here: espeak-ng's stress through the tests-only hatch (untracked), so the export has no stress_labeller
# (an A4′ export's metadata is tested in tests/test_s2_labels.py)
LEGACY_S2 = {"round2_s2": ["+data.stress_labels_source=espeak_legacy", "engine.experiment=null"]}


@pytest.mark.parametrize("arm, stress", [("round1", "none"), ("round1_marks", "marks")])
def test_export_state_default_arms(arm, stress):
    c = cfg(f"experiment={arm}", *LEGACY_S2.get(arm, []))
    state = roundtrip(MatchaAdapter(c).export_state())
    stats = c.data.data_statistics
    assert state == {
        "n_spks": 1,
        "frontend": {"name": "ro_tts_frontend", "version": FRONTEND_VERSION, "stress_mode": stress},
        "mel_contract_sha256": CONTRACT_V1.sha256,
        "mel_normalisation": {"kind": "mean_std", "mean": stats.mel_mean, "std": stats.mel_std},
    }
    assert not EXPORT_KEYS & state.keys()


@pytest.mark.parametrize("adapt", [None, "bas"])
@pytest.mark.parametrize("arm, stress", [("round1_spk", "none"), ("round2_s2", "factorised")])
def test_export_state_speaker_arm(adapt, arm, stress):
    m = smap(adapt)
    state = roundtrip(MatchaAdapter(cfg(f"experiment={arm}", *LEGACY_S2.get(arm, [])), speakers=m).export_state())
    assert state["speaker_map"] == m.model_dump(mode="json") and state["speaker_map_sha256"] == m.sha256
    assert state["speaker_ids"] == m.index and state["n_spks"] == 16 + (adapt is not None)
    if adapt:
        assert state["speaker_ids"][adapt] == 16
    assert SpeakerMap.from_checkpoint(state) == m
    assert state["frontend"]["stress_mode"] == stress and state["mel_contract_sha256"] == CONTRACT_V1.sha256
    assert not EXPORT_KEYS & state.keys()


def _weights(*overrides, speakers=None):
    torch.manual_seed(0)
    return MatchaAdapter(cfg(*overrides, SMALL), speakers=speakers).build_model().state_dict()


@pytest.fixture(scope="module")
def plain_base():
    return {"model": _weights("experiment=round1")}


@pytest.fixture(scope="module")
def spk_base():
    return {"model": _weights("experiment=round1_spk", speakers=smap())} | smap().state()


def test_check_init_accepts_a_matching_base(plain_base, spk_base, tmp_path):
    adapt = ["adapt=bas_10", f"engine.init_from={tmp_path / 'base.pt'}", SMALL]
    MatchaAdapter(cfg("experiment=round1", *adapt)).check_init(plain_base)
    MatchaAdapter(cfg("experiment=round1", *adapt)).check_init(plain_base | {"config": {"arm": "round1"}})
    MatchaAdapter(cfg("experiment=round1_spk", *adapt), speakers=smap("bas")).check_init(spk_base)


def test_check_init_refusals(plain_base, spk_base, tmp_path):
    adapt = ["adapt=bas_10", f"engine.init_from={tmp_path / 'base.pt'}", SMALL]
    plain = MatchaAdapter(cfg("experiment=round1", *adapt))
    with pytest.raises(ValueError, match="trained for arm round1_marks, not round1"):
        plain.check_init(plain_base | {"config": {"arm": "round1_marks"}})
    with pytest.raises(ValueError, match="has a speaker map"):
        plain.check_init(spk_base)
    with pytest.raises(RuntimeError, match="stress_emb"):  # n_stress: the strict dry-run load
        s2 = MatchaAdapter(cfg("experiment=round2_s2", *adapt, *LEGACY_S2["round2_s2"]), speakers=smap("bas"))
        s2.check_init(spk_base)  # a speaker base without the stress table
    spk = MatchaAdapter(cfg("experiment=round1_spk", *adapt), speakers=smap("bas"))
    with pytest.raises(ValueError, match="has no speaker map"):
        spk.check_init(plain_base)
    with pytest.raises(ValueError, match="is an adaptation of 'sgs', not a base"):
        spk.check_init(spk_base | smap("sgs").state())
    other = SpeakerMap.build((*SPEAKERS[:15], "t15"), n_spks=16)
    with pytest.raises(ValueError, match="another speaker map"):
        spk.check_init(spk_base | other.state())


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_engine_writes_resolved_config_and_export_metadata(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text("\n".join(VAL.read_text(encoding="utf-8").splitlines()[:4]) + "\n", encoding="utf-8")
    overrides = [
        "experiment=round1", "seed=3", f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}",
        "data.batch_size=2", "data.num_workers=0", SMALL, "engine.max_steps=2", "engine.log_every=1",
        "engine.validation_every=0", f"run_root={tmp_path}", "run_label=run", "engine.mixed_precision=no",
    ]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(
        [sys.executable, "-m", "matcha.train_engine", *overrides],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-6000:]
    run_dir = tmp_path / "run" / "seed-3"
    resolved = cfg(*overrides).model_dump(mode="json", by_alias=True)
    assert json.loads((run_dir / "config.json").read_text()) == resolved
    index = json.loads((run_dir / "exports" / "index.json").read_text())
    assert [e["step"] for e in index["exports"]] == [2]
    export = torch.load(run_dir / "exports" / index["exports"][0]["file"], weights_only=True)
    adapter_state = MatchaAdapter(cfg(*overrides)).export_state()
    assert {k: export[k] for k in adapter_state} == adapter_state
    assert export["config"] == resolved and export["step"] == 2 and export["format"] == "ro_tts.export/1"
