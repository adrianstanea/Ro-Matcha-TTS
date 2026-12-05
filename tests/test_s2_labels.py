"""S2 trains on A4′ stress labels (research/26 amendments A4 and A15, ADR 0021 item 5 and its addendum), not on
espeak-ng's own marks. Since A15 the labeller has no tagger and the stress ids are 0 unstressed, 1 primary,
2 secondary, 3 unknown (``model.n_stress`` 4).

CRITERIA (fixed before the label path was written):

- Config: ``round2_s2`` (stress_mode factorised) is refused without ``data.stress_labels`` (sidecar + sha256),
  with a message naming A4; ``none``/``marks`` arms refuse a sidecar and the hatch; sidecar and hatch together
  are refused; a malformed sha256 is refused. The hatch ``data.stress_labels_source=espeak_legacy`` is a
  validator-enforced literal, refused on any MLflow-tracked run (``engine.experiment`` set) and set in no config
  file, so no registered run can use it. Default arms resolve to the same config as before (no new keys).
- Data path: the datamodule reads the sidecar once; another sha256 is refused; the tokens equal the espeak-ng
  path's, byte for byte, and the stress ids are the labels' projection (``project_stress``) and differ from
  espeak-ng's somewhere, in the training and the validation set; an utterance missing from the sidecar raises at
  setup; no RNG draw.
- A15 (added with contract/a4prime): a sidecar whose words RoLEX can't stress (OOV) gives the unknown id 3, and
  the round2_s2 model trains on it (finite losses, a gradient on the unknown row); an adapter whose model has
  another number of stress rows than the sidecar's 4 ids is refused.
- Identity: ``stress_labels_sha256`` (the sidecar's sha256) is in the hashed identity config, the sidecar path
  is not (a moved sidecar is the same run), and another sidecar is another run.
- Export: ``frontend.stress_labeller = {id, sha256, header}`` from the loaded sidecar; refused without it.
- Adaptation base (S2 review I1): ``check_init`` refuses a base whose export's ``frontend.stress_labeller``
  presence differs from ``data.stress_labels`` being set (an espeak-ng/hatch base seeding a labelled adaptation, a
  labelled base adapted through the hatch), a labelled base with another sidecar (sha256 and header), a forged
  base with this sidecar's sha256 but another header, and, for a labelled adaptation, a base that records no
  labeller (an engine checkpoint, not an export) or an adapter without the loaded sidecar. A labelled base adapted
  with its own sidecar, and a hatch base adapted through the hatch, are accepted.

The tests run anywhere the fork's tests run: synthetic manifest rows with hand-written espeak-style phonemes,
tiny wav files, a synthetic RoLEX (``ro_tts_frontend.testing``; no tagger since A15). The real-row end-to-end checks
(engine run, export, backend) are in tests/test_backend.py and tests/test_engine_resume.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.adapter import MatchaAdapter  # noqa: E402
from matcha.engine_config import ESPEAK_LEGACY  # noqa: E402
from matcha.train_engine import build_datamodule, load_config  # noqa: E402

from ro_tts_data.speakers import SpeakerMap  # noqa: E402
from ro_tts_frontend import encode  # noqa: E402
from ro_tts_frontend.s2_labels import StressLabelsError, StressLabelStore  # noqa: E402
from ro_tts_frontend.stress_labels import LABELLER_ID, label_stress, project_stress  # noqa: E402
from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar  # noqa: E402

SHA = "ab" * 32
LABELS = f"data.stress_labels={{sidecar:'/store/stress/labels.jsonl',sha256:'{SHA}'}}"
HATCH = f"+data.stress_labels_source={ESPEAK_LEGACY}"
UNTRACKED = "engine.experiment=null"
# S2 is a speaker arm (research/26 §3.1: R1-spk plus stress ids; contract/exit-codes), n_spks 16: its datamodule maps
# each row's speaker through a 16-speaker map holding the rows' speaker (DATA_MAP), its adapters take an S2 base's map
# (BASE_MAP) or its adaptation to bas (ADAPT_MAP), and every S2 base carries BASE_MAP, so the labeller checks are
# reached after the speaker-map checks.
_SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
DATA_MAP = SpeakerMap.build((*_SPEAKERS[:15], "bas"), n_spks=16)
BASE_MAP = SpeakerMap.build(_SPEAKERS, n_spks=16)
ADAPT_MAP = SpeakerMap.build(_SPEAKERS, n_spks=16, adapt_speaker="bas")
ROWS = [
    {"id": "u1", "speaker": "bas", "text": "Tata fabrică mobilă.", "phonemes": "tˈata fabrˈikə mobˈilə."},
    {"id": "u2", "speaker": "bas", "text": "Copiii văd case.", "phonemes": "kopˈiji vˈəd kˈase."},
    {"id": "u3", "speaker": "bas", "text": "Mama are mere.", "phonemes": "mˈama ˈare mˈere."},
]


def load(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=list(overrides)))


# --- config ---------------------------------------------------------------------------------------------------


def test_s2_without_a_sidecar_is_refused_with_the_reason():
    with pytest.raises(ValidationError, match=r"needs data.stress_labels=.*A4.*ADR 0021"):
        load("experiment=round2_s2")


@pytest.mark.parametrize("arm", ["round1", "round1_marks", "round1_spk"])
@pytest.mark.parametrize("extra", [LABELS, HATCH], ids=["sidecar", "hatch"])
def test_other_arms_refuse_a_sidecar_and_the_hatch(arm, extra):
    with pytest.raises(ValidationError, match="has no stress ids"):
        load(f"experiment={arm}", extra, UNTRACKED)


def test_sidecar_and_hatch_are_exclusive():
    with pytest.raises(ValidationError, match="exclusive"):
        load("experiment=round2_s2", LABELS, HATCH, UNTRACKED)


@pytest.mark.parametrize("sha", ["abc", "AB" * 32, "g" * 64])
def test_malformed_sha256_is_refused(sha):
    with pytest.raises(ValidationError, match="sha256"):
        load("experiment=round2_s2", f"data.stress_labels={{sidecar:'/x.jsonl',sha256:'{sha}'}}")


def test_hatch_is_refused_on_a_tracked_run_and_only_takes_its_literal():
    with pytest.raises(ValidationError, match=r"tests and gates only.*MLflow-tracked"):
        load("experiment=round2_s2", HATCH)  # engine.experiment = round2-matcha
    with pytest.raises(ValidationError, match="espeak_legacy"):
        load("experiment=round2_s2", "+data.stress_labels_source=espeak", UNTRACKED)
    cfg = load("experiment=round2_s2", HATCH, UNTRACKED)
    assert cfg.data.stress_labels_source == ESPEAK_LEGACY and cfg.data.stress_labels is None


def test_no_config_file_sets_the_hatch():
    found = [p for p in (ROOT / "configs").rglob("*.yaml") if ESPEAK_LEGACY in p.read_text(encoding="utf-8")]
    assert found == []


def test_s2_with_a_sidecar_validates():
    cfg = load("experiment=round2_s2", LABELS)
    assert cfg.data.stress_labels.sidecar == "/store/stress/labels.jsonl" and cfg.data.stress_labels.sha256 == SHA
    assert cfg.engine.experiment == "round2-matcha" and cfg.data.stress_labels_source is None


@pytest.mark.parametrize("arm", ["round1", "round1_marks", "round1_spk"])
def test_default_arms_have_no_new_keys(arm):
    cfg = load(f"experiment={arm}")
    assert not {"stress_labels", "stress_labels_source"} & cfg.model_dump(mode="json", by_alias=True)["data"].keys()
    assert not {"stress_labels", "stress_labels_source"} & cfg.identity_config()["data"].keys()
    assert "stress_labels_sha256" not in cfg.identity_config()


# --- identity --------------------------------------------------------------------------------------------------


def test_identity_has_the_sidecar_hash_not_its_path():
    ident = load("experiment=round2_s2", LABELS).identity_config()
    assert ident["stress_labels_sha256"] == SHA and "stress_labels" not in ident["data"]
    moved = load("experiment=round2_s2", f"data.stress_labels={{sidecar:'/elsewhere/l.jsonl',sha256:'{SHA}'}}")
    assert moved.identity_config() == ident
    other = load(
        "experiment=round2_s2", f"data.stress_labels={{sidecar:'/store/stress/labels.jsonl',sha256:'{'cd' * 32}'}}"
    )
    assert other.identity_config() != ident
    hatch = load("experiment=round2_s2", HATCH, UNTRACKED).identity_config()
    assert "stress_labels_sha256" not in hatch and hatch["data"]["stress_labels_source"] == ESPEAK_LEGACY


def test_run_identity_hashes_the_sidecar(tmp_path):
    from ro_tts_train import run_identity

    manifest = tmp_path / "train.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    a = run_identity(load("experiment=round2_s2", LABELS).identity_config(), str(ROOT), str(manifest))
    other = f"data.stress_labels={{sidecar:'/store/stress/labels.jsonl',sha256:'{'cd' * 32}'}}"
    b = run_identity(load("experiment=round2_s2", other).identity_config(), str(ROOT), str(manifest))
    assert a["config_sha256"] != b["config_sha256"]


# --- data path -------------------------------------------------------------------------------------------------


@pytest.fixture
def s2_data(tmp_path):
    """Synthetic train/valid manifests (tiny wavs), a first-vowel RoLEX over their texts and the sidecar of all
    rows."""
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    rows = []
    for k, r in enumerate(ROWS):
        wav = wavs / f"{r['id']}.wav"
        sf.write(wav, 0.1 * np.sin(np.arange(6000) * (0.05 + 0.01 * k)).astype(np.float32), 22050)
        rows.append(r | {"audio": str(wav)})
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    lex = first_vowel_rolex([r["text"] for r in rows], tmp_path / "rolex.txt")
    sidecar = tmp_path / "labels.jsonl"
    sha = write_test_sidecar(rows, sidecar, lex)
    labels = f"data.stress_labels={{sidecar:'{sidecar}',sha256:'{sha}'}}"
    return {"rows": rows, "manifest": manifest, "lex": lex, "sidecar": sidecar, "sha": sha, "labels": labels}


def _cfg(s2_data, *extra):
    m = s2_data["manifest"]
    return load(
        "experiment=round2_s2", f"data.train_filelist_path={m}", f"data.valid_filelist_path={m}", "data.num_workers=0",
        *extra,
    )  # fmt: skip


def test_datasets_tokens_are_espeaks_and_stress_follows_the_labels(s2_data):
    torch.manual_seed(0)
    rng = torch.get_rng_state()
    dm = build_datamodule(_cfg(s2_data, s2_data["labels"]), DATA_MAP)
    assert torch.equal(rng, torch.get_rng_state())
    ref = build_datamodule(_cfg(s2_data, HATCH, UNTRACKED), DATA_MAP)
    assert dm.trainset.stress_labels is dm.validset.stress_labels  # read once
    assert dm.trainset.stress_labels.sha256 == s2_data["sha"] and ref.trainset.stress_labels is None
    by_id = {r["id"]: r for r in s2_data["rows"]}
    for ds, espeak in ((dm.trainset, ref.trainset), (dm.validset, ref.validset)):
        moved = 0
        for i in range(len(ds)):
            row = ds.filepaths_and_text[i]
            assert espeak.filepaths_and_text[i]["id"] == row["id"]  # same shuffle (same seed, no extra draw)
            item, base = ds[i], espeak[i]
            assert torch.equal(item["x"], base["x"]) and torch.equal(item["y"], base["y"])
            assert item["x"].tolist() == encode(row["phonemes"], row["text"], blank_id=0).tokens
            labels = label_stress(by_id[row["id"]]["text"], lexicon=s2_data["lex"])
            assert item["stress"].tolist() == project_stress(row["phonemes"], labels, row["text"]).stress
            moved += not torch.equal(item["stress"], base["stress"])
        assert moved  # the labels are not espeak-ng's stress
    assert torch.equal(rng, torch.get_rng_state())


@pytest.fixture
def unknown_labels(s2_data, tmp_path):
    """A sidecar whose RoLEX covers only u1's words: u2 and u3 are OOV, so their vowels get the unknown id 3."""
    lex = first_vowel_rolex([s2_data["rows"][0]["text"]], tmp_path / "partial-rolex.txt")
    sidecar = tmp_path / "unknown.jsonl"
    sha = write_test_sidecar(s2_data["rows"], sidecar, lex)
    return f"data.stress_labels={{sidecar:'{sidecar}',sha256:'{sha}'}}"


def test_unknown_stress_id_trains(s2_data, unknown_labels):
    """A15 b: id 3 (unknown) reaches the 4-row stress embedding without an error and gets a gradient."""
    from matcha.data.text_mel_datamodule import TextMelBatchCollate

    cfg = _cfg(s2_data, unknown_labels, "model.decoder.num_mid_blocks=1")
    assert cfg.model.n_stress == 4
    dm = build_datamodule(cfg, DATA_MAP)
    batch = TextMelBatchCollate(cfg.data.n_spks)([dm.trainset[i] for i in range(len(dm.trainset))])
    assert int(batch["stress"].max()) == 3 and int((batch["stress"] == 3).sum()) >= 4
    adapter = MatchaAdapter(cfg, speakers=DATA_MAP, stress_labels=dm.trainset.stress_labels)
    torch.manual_seed(0)
    model = adapter.build_model()
    assert model.encoder.stress_emb.weight.shape[0] == 4
    torch.manual_seed(1)
    loss, logs = adapter.training_step(model, batch)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in logs.values())
    loss.backward()
    grad = model.encoder.stress_emb.weight.grad
    assert grad is not None and grad[3].abs().sum() > 0


def test_a_stress_table_of_another_size_is_refused(s2_data):
    """The config pins round2_s2 to n_stress 4 (Literal[0, 4]); the adapter's sidecar check is the second line of
    defence (a config built around the validator, as a 3-row model from before A15 would be)."""
    cfg = _cfg(s2_data, s2_data["labels"])
    store = build_datamodule(cfg, DATA_MAP).trainset.stress_labels
    old = cfg.model_copy(update={"model": cfg.model.model_copy(update={"n_stress": 3})})
    with pytest.raises(StressLabelsError, match="4 stress ids.*has 3 rows"):
        MatchaAdapter(old, speakers=BASE_MAP, stress_labels=store)
    with pytest.raises(ValidationError, match="n_stress"):
        _cfg(s2_data, s2_data["labels"], "model.n_stress=3")


def test_datamodule_refuses_another_sidecar_hash(s2_data):
    cfg = _cfg(s2_data, f"data.stress_labels={{sidecar:'{s2_data['sidecar']}',sha256:'{'0' * 64}'}}")
    with pytest.raises(StressLabelsError, match="sha256"):
        build_datamodule(cfg, DATA_MAP)


def test_missing_utterance_raises(s2_data, tmp_path):
    partial = tmp_path / "partial.jsonl"
    sha = write_test_sidecar(s2_data["rows"][:2], partial, s2_data["lex"])
    cfg = _cfg(s2_data, f"data.stress_labels={{sidecar:'{partial}',sha256:'{sha}'}}")
    with pytest.raises(StressLabelsError, match=r"1 manifest utterance\(s\) are not in .*\['u3'\]"):
        build_datamodule(cfg, DATA_MAP)


def test_dataset_refuses_labels_on_a_mode_without_stress_ids(s2_data):
    from matcha.data.text_mel_datamodule import TextMelDataset

    store = StressLabelStore.load(s2_data["sidecar"], s2_data["sha"])
    with pytest.raises(ValueError, match="stress_mode factorised"):
        TextMelDataset(s2_data["manifest"], 1, ["romanian_cleaners"], stress_mode="none", stress_labels=store)


# --- adapter export --------------------------------------------------------------------------------------------


def test_export_state_records_the_labeller(s2_data):
    cfg = _cfg(s2_data, s2_data["labels"])
    store = build_datamodule(cfg, DATA_MAP).trainset.stress_labels
    fe = MatchaAdapter(cfg, speakers=BASE_MAP, stress_labels=store).export_state()["frontend"]
    assert fe["stress_labeller"] == {
        "id": LABELLER_ID,
        "sha256": s2_data["sha"],
        "header": store.header.model_dump(mode="json"),
    }
    assert fe["stress_mode"] == "factorised"
    with pytest.raises(RuntimeError, match="stress-label sidecar"):
        MatchaAdapter(cfg, speakers=BASE_MAP).export_state()
    with pytest.raises(ValueError, match=r"not the one data.stress_labels names"):
        MatchaAdapter(_cfg(s2_data, HATCH, UNTRACKED), speakers=BASE_MAP, stress_labels=store)
    hatch = MatchaAdapter(_cfg(s2_data, HATCH, UNTRACKED), speakers=BASE_MAP).export_state()
    assert "stress_labeller" not in hatch["frontend"] and hatch["n_spks"] == 16
    assert "stress_labeller" not in MatchaAdapter(load("experiment=round1")).export_state()["frontend"]


# --- adaptation base (S2 review I1) ----------------------------------------------------------------------------

SMALL = "model.decoder.num_mid_blocks=1"


@pytest.fixture
def bases(s2_data, tmp_path):
    """The adaptation configs (labelled, hatch) and base states with real round2_s2 weights: exports of a labelled
    run, of a run labelled with another RoLEX (another sidecar), of a hatch run, and an engine checkpoint (no
    export metadata)."""
    store = StressLabelStore.load(s2_data["sidecar"], s2_data["sha"])
    other_lex = first_vowel_rolex([r["text"] for r in s2_data["rows"]] + ["Altă casă."], tmp_path / "other.txt")
    other_path = tmp_path / "other.jsonl"
    other_sha = write_test_sidecar(s2_data["rows"], other_path, other_lex)
    other = StressLabelStore.load(other_path, other_sha)
    other_labels = f"data.stress_labels={{sidecar:'{other_path}',sha256:'{other_sha}'}}"
    adapt = ("adapt=bas_10", f"engine.init_from={tmp_path / 'base.pt'}", SMALL, UNTRACKED)
    torch.manual_seed(0)
    weights = MatchaAdapter(_cfg(s2_data, s2_data["labels"], SMALL), speakers=BASE_MAP).build_model().state_dict()

    def export(cfg, labels=None):
        return MatchaAdapter(cfg, speakers=BASE_MAP, stress_labels=labels).export_state() | {
            "config": {"arm": "round2_s2"},
            "model": weights,
        }

    return {
        "store": store,
        "labelled_cfg": _cfg(s2_data, s2_data["labels"], *adapt),
        "hatch_cfg": _cfg(s2_data, HATCH, *adapt),
        "labelled": export(_cfg(s2_data, s2_data["labels"], SMALL), store),
        "other": export(_cfg(s2_data, other_labels, SMALL), other),
        "other_store": other,
        "hatch": export(_cfg(s2_data, HATCH, UNTRACKED, SMALL)),
        "checkpoint": {"model": weights, "adapter": BASE_MAP.state(), "identity": {}, "engine": {}},
    }


def _labelled(bases, loaded=True):
    """An S2 adaptation on A4′ labels (the base's map plus bas), with the loaded sidecar unless ``loaded=False``."""
    return MatchaAdapter(bases["labelled_cfg"], speakers=ADAPT_MAP, stress_labels=bases["store"] if loaded else None)


def _hatch(bases):
    return MatchaAdapter(bases["hatch_cfg"], speakers=ADAPT_MAP)


def test_check_init_accepts_a_base_with_this_runs_labeller(bases):
    _labelled(bases).check_init(bases["labelled"])
    _hatch(bases).check_init(bases["hatch"])  # hatch base, hatch adaptation (tests only)
    _hatch(bases).check_init(bases["checkpoint"])  # no sidecar: weights shapes decide


def test_check_init_refuses_a_labelled_base_with_another_sidecar(bases):
    adapter = _labelled(bases)
    with pytest.raises(StressLabelsError, match=f"sidecar sha256 {bases['other_store'].sha256}"):
        adapter.check_init(bases["other"])
    forged = bases["labelled"] | {
        "frontend": bases["labelled"]["frontend"]
        | {
            "stress_labeller": bases["store"].export_state()
            | {"header": bases["other_store"].header.model_dump(mode="json")}
        }
    }
    with pytest.raises(StressLabelsError, match="rolex_sha256"):
        adapter.check_init(forged)


def test_check_init_refuses_an_espeak_base_for_a_labelled_adaptation(bases):
    with pytest.raises(StressLabelsError, match="was not trained on A4 stress labels"):
        _labelled(bases).check_init(bases["hatch"])


def test_check_init_refuses_a_labelled_base_through_the_hatch(bases):
    with pytest.raises(StressLabelsError, match=r"was trained on A4 stress labels.*no data.stress_labels"):
        _hatch(bases).check_init(bases["labelled"])


def test_check_init_refuses_a_checkpoint_base_for_a_labelled_adaptation(bases):
    with pytest.raises(StressLabelsError, match=r"records no frontend.*can't prove which stress labeller"):
        _labelled(bases).check_init(bases["checkpoint"])


def test_check_init_of_a_labelled_adaptation_needs_the_loaded_sidecar(bases):
    with pytest.raises(StressLabelsError, match="needs this run's loaded stress-label sidecar"):
        _labelled(bases, loaded=False).check_init(bases["labelled"])
