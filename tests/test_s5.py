"""S5, lexical stress into the duration predictor only (research/35 §2; docs/collab/contract/S5-G1-brief.md).

Pre-registered CPU gates (the criteria were fixed in the brief and written here before the S5 code was run). S5 =
``experiment=round2_s5``: R1-spk plus ``model.dp_stress={n: 4, dim: 64}``, ``model.n_stress=0``, stress ids from the
A4′ sidecar (``data.stress_mode=factorised``, ``data.stress_labels``). Since research/26 A15 (b) the ids are 0
unstressed, 1 primary, 2 secondary, 3 unknown, the same 4 as S2's; the first version of these gates (on the launch
pin 649e8f9) had 3. P0 (every existing arm unchanged) is tests/test_s5_unchanged.py; P5 (inference) is in
tests/test_backend.py; P4 (V100) is not a CPU gate.

- **P1, zero init = R1-spk at step 0.** Built after the same ``set_seed`` with the same speaker map: S5's ``state_dict``
  is R1-spk's (same keys in the same order, same bytes) plus exactly ``encoder.proj_w.conv_1_extra`` (zero,
  (filter_channels_dp, 64, kernel)) and ``encoder.dp_stress_emb.weight`` ((4, 64), nonzero, drawn from the derived
  seed); the global RNG state after building is the same. Full size, train mode, the same batch and global seed (S5's
  with stress ids 0-3, unknown included): the three losses, every shared gradient and the RNG state afterwards are
  bitwise equal (``torch.equal``). Eval-mode synthesis with a generator: every output tensor is bitwise equal. Every id
  reaches the duration predictor: with the DP's extra weights set nonzero, the 4 constant id sequences 0, 1, 2, 3 give 4
  different ``logw`` (the unknown id 3 is its own row, not dropped or folded into another).
- **P2, gradient routing**, one backward from the zero init: ``conv_1_extra`` gets a nonzero gradient from
  ``dur_loss`` and none from ``prior_loss`` or ``diff_loss``; the embedding gets none from ``prior_loss`` or
  ``diff_loss`` (and an exact zero from ``dur_loss``, through the zero weights). After one Adam step on the total
  loss, the embedding gets a nonzero gradient from ``dur_loss`` and still none from the others. At both points no
  parameter outside the duration predictor and the embedding gets a gradient from ``dur_loss`` (the detach).
  "None" means no gradient or an all-zero one.
- **P3, data**: for every item of the train and validation sets, the S5 datamodule's tokens (and mels, speaker
  ids) are byte-identical to R1-spk's, its stress ids equal S2's for the same sidecar (and are not all zero);
  building draws no RNG. The sidecar's RoLEX lacks the words of one row, so that row's ids hold the unknown id 3,
  which the S5 datamodule keeps (as S2's does). A missing sidecar is refused: no ``data.stress_labels`` (config), a
  sidecar path that doesn't exist, and a sidecar without one of the manifest's utterances. The adapter checks the
  sidecar's 4 ids against the DP embedding's ``n`` (``StressLabelStore.check_n_stress``): accepted for S5
  (``n_stress`` 0, ``dp_stress.n`` 4), refused for a 3-row DP embedding.
- **Config**: round2_s5 equals round1_spk except arm, round, run name, tags, stress mode, ``dp_stress`` and the sidecar;
  the derived embedding seed depends on the run seed. Refused: round2_s5 without a sidecar, without ``dp_stress``, with
  ``n_stress`` 4, with one speaker, with ``stress_mode`` none, ``dp_stress`` on another arm, ``dp_stress`` with word
  features, ``n`` other than 4 (3, the pre-A15 value, included), ``dim`` 0, unknown keys; the espeak_legacy hatch rules
  are S2's (refused on a tracked run, exclusive with the sidecar). The resolved config and the identity record
  ``dp_stress``.
- **Model refusals** (part of P5): an S5 encoder refuses a forward without stress ids and refuses ids for the
  encoder itself; a non-S5 encoder refuses duration-predictor ids; the DP refuses extra channels it doesn't have
  and missing ones.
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
sys.path.insert(0, str(ROOT / "tests"))

from test_s5_unchanged import ragged_batch, speakers_for, step0  # noqa: E402

from matcha.adapter import MatchaAdapter, dp_stress_seed  # noqa: E402
from matcha.engine_config import ESPEAK_LEGACY  # noqa: E402
from matcha.models.components.text_encoder import DurationPredictor, dp_stress_embedding  # noqa: E402
from matcha.train_engine import build_datamodule, load_config, speaker_map  # noqa: E402
from ro_tts_frontend.s2_labels import StressLabelsError  # noqa: E402
from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar  # noqa: E402

SEED = 1
SHA = "ab" * 32
LABELS = f"data.stress_labels={{sidecar:'/store/stress/labels.jsonl',sha256:'{SHA}'}}"
HATCH = f"+data.stress_labels_source={ESPEAK_LEGACY}"
UNTRACKED = "engine.experiment=null"
NEW_KEYS = ["encoder.proj_w.conv_1_extra", "encoder.dp_stress_emb.weight"]
DP_PREFIXES = ("encoder.proj_w.", "encoder.dp_stress_emb.")


def load(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=list(overrides)))


def build(arm: str, seed: int = SEED):
    from accelerate.utils import set_seed

    c = load(f"experiment={arm}", f"seed={seed}", *([LABELS] if arm == "round2_s5" else []))
    set_seed(c.seed)
    model = MatchaAdapter(c, speakers=speakers_for("round1_spk")).build_model()
    return c, model, torch.get_rng_state()


def stress_ids(batch: dict) -> torch.Tensor:
    """Per-token ids 0-3 (3 = unknown, research/26 A15 b) on the valid positions, 0 in the padding, as the collate
    pads them; every id occurs."""
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, 4, batch["x"].shape, generator=g)
    for i, n in enumerate(batch["x_lengths"]):
        ids[i, n:] = 0
    valid = torch.cat([ids[i, :n] for i, n in enumerate(batch["x_lengths"])])
    assert set(valid.tolist()) == {0, 1, 2, 3}
    return ids


# --- P1: zero init = R1-spk at step 0 --------------------------------------------------------------------------


def test_p1_state_dict_is_r1spk_plus_two_entries_and_the_rng_is_untouched():
    c, s5, rng_s5 = build("round2_s5")
    _, spk, rng_spk = build("round1_spk")
    a, b = s5.state_dict(), spk.state_dict()
    assert [k for k in a if k not in NEW_KEYS] == list(b)
    assert sorted(set(a) - set(b)) == sorted(NEW_KEYS)
    for k, v in b.items():
        assert a[k].dtype == v.dtype and torch.equal(a[k], v), k
    extra, emb = a["encoder.proj_w.conv_1_extra"], a["encoder.dp_stress_emb.weight"]
    dp = c.model.encoder.duration_predictor_params
    assert extra.shape == (dp.filter_channels_dp, 64, dp.kernel_size) and not extra.any()
    assert emb.shape == (4, 64) and emb.dtype == torch.float32 and emb.abs().sum() > 0
    assert torch.equal(emb, torch.randn(4, 64, generator=torch.Generator().manual_seed(dp_stress_seed(SEED))))
    assert torch.equal(rng_s5, rng_spk)
    other = build("round2_s5", seed=2)[1].state_dict()["encoder.dp_stress_emb.weight"]
    assert not torch.equal(other, emb)  # the derived seed follows the run seed


def test_p1_step0_losses_and_shared_gradients_are_bitwise_r1spks():
    _, s5, _ = build("round2_s5")
    _, spk, _ = build("round1_spk")
    batch = ragged_batch()
    a = step0(s5, batch, stress=stress_ids(batch))
    b = step0(spk, batch, stress=torch.zeros_like(batch["x"]))  # R1-spk batches carry zero ids; ignored
    for x, y in zip(a["losses"], b["losses"], strict=True):
        assert torch.equal(x, y)
    assert torch.equal(a["rng"], b["rng"])
    assert set(b["grads"]) <= set(a["grads"])
    for name, g in b["grads"].items():
        assert torch.equal(a["grads"][name], g), name


def test_p1_synthesis_is_bitwise_r1spks():
    _, s5, _ = build("round2_s5")
    _, spk, _ = build("round1_spk")
    batch = ragged_batch()
    outs = []
    for model, stress in ((s5, stress_ids(batch)), (spk, None)):
        model.eval()
        out = model.synthesise(
            batch["x"], batch["x_lengths"], n_timesteps=3, temperature=0.667, spks=batch["spks"], stress=stress,
            generator=torch.Generator().manual_seed(5),
        )  # fmt: skip
        outs.append({k: v for k, v in out.items() if k != "rtf"})
    assert outs[0].keys() == outs[1].keys()
    for k in outs[0]:
        assert torch.equal(outs[0][k], outs[1][k]), k


def test_p1_every_stress_id_reaches_the_duration_predictor_unknown_included():
    _, s5, _ = build("round2_s5")
    s5.eval()
    extra = s5.encoder.proj_w.conv_1_extra
    with torch.no_grad():
        extra.copy_(torch.randn(extra.shape, generator=torch.Generator().manual_seed(0)))
    batch = ragged_batch()
    x, xl, sp = batch["x"], batch["x_lengths"], s5.spk_emb(batch["spks"])
    with torch.no_grad():
        logw = [s5.encoder(x, xl, sp, dp_stress=torch.full_like(x, k))[1] for k in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.equal(logw[i], logw[j]), (i, j)


# --- P2: gradient routing --------------------------------------------------------------------------------------


def _grads(model, loss) -> dict:
    params = dict(model.named_parameters())
    grads = torch.autograd.grad(loss, list(params.values()), retain_graph=True, allow_unused=True)
    return {n: g for n, g in zip(params, grads, strict=True) if g is not None and g.any()}


def _losses(model, batch, ids):
    model.train()
    torch.manual_seed(5)
    dur, prior, diff, _ = model(**batch, stress=ids)
    return dur, prior, diff


def _check_routing(model, batch, ids, *, embedding_moves: bool):
    dur, prior, diff = _losses(model, batch, ids)
    from_dur, from_prior, from_diff = _grads(model, dur), _grads(model, prior), _grads(model, diff)
    assert "encoder.proj_w.conv_1_extra" in from_dur
    assert ("encoder.dp_stress_emb.weight" in from_dur) == embedding_moves
    for other in (from_prior, from_diff):
        assert not set(NEW_KEYS) & set(other)
    leaked = sorted(n for n in from_dur if not n.startswith(DP_PREFIXES))
    assert not leaked, leaked  # the detach: dur_loss reaches the DP and the embedding only
    return dur + prior + diff


def test_p2_gradients_reach_the_new_weights_from_the_duration_loss_only():
    _, model, _ = build("round2_s5")
    batch = ragged_batch()
    ids = stress_ids(batch)
    total = _check_routing(model, batch, ids, embedding_moves=False)  # zero extra weights: the embedding is still
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    opt.zero_grad()
    total.backward()
    opt.step()
    assert model.encoder.proj_w.conv_1_extra.any()
    _check_routing(model, batch, ids, embedding_moves=True)  # after one step it learns, from dur_loss only


# --- P3: data --------------------------------------------------------------------------------------------------

ROWS = [
    {"id": "u1", "speaker": "bas", "text": "Tata fabrică mobilă.", "phonemes": "tˈata fabrˈikə mobˈilə."},
    {"id": "u2", "speaker": "cau", "text": "Copiii văd case.", "phonemes": "kopˈiji vˈəd kˈase."},
    {"id": "u3", "speaker": "dcs", "text": "Mama are mere.", "phonemes": "mˈama ˈare mˈere."},
]


@pytest.fixture
def s5_data(tmp_path):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    rows = []
    for k, r in enumerate(ROWS):
        wav = wavs / f"{r['id']}.wav"
        sf.write(wav, 0.1 * np.sin(np.arange(6000) * (0.05 + 0.01 * k)).astype(np.float32), 22050)
        # ro_tts_data.contracts.ManifestRow (speaker_map reads the manifest through it): the provenance fields too
        rows.append(r | {"audio": str(wav), "audio_source": "original", "text_seen_in_train": False})
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    # u3's words are not in the RoLEX: A4′ labels them unknown (id 3, research/26 A15 a-b)
    lex = first_vowel_rolex([r["text"] for r in rows if r["id"] != "u3"], tmp_path / "rolex.txt")
    sidecar = tmp_path / "labels.jsonl"
    sha = write_test_sidecar(rows, sidecar, lex)
    return {"rows": rows, "manifest": manifest, "lex": lex, "sidecar": sidecar, "sha": sha,
            "labels": f"data.stress_labels={{sidecar:'{sidecar}',sha256:'{sha}'}}"}  # fmt: skip


def _cfg(d, arm, *extra):
    m = d["manifest"]
    spk = ["data.n_spks=3"] if arm in ("round1_spk", "round2_s2", "round2_s5") else []  # the speaker arms
    return load(
        f"experiment={arm}", f"data.train_filelist_path={m}", f"data.valid_filelist_path={m}", "data.num_workers=0",
        *spk, *extra,
    )  # fmt: skip


def test_p3_tokens_are_r1spks_and_stress_ids_are_s2s(s5_data):
    s5_cfg = _cfg(s5_data, "round2_s5", s5_data["labels"])
    spk_cfg = _cfg(s5_data, "round1_spk")
    torch.manual_seed(0)
    rng = torch.get_rng_state()
    speakers = speaker_map(s5_cfg)
    s5 = build_datamodule(s5_cfg, speakers)
    spk = build_datamodule(spk_cfg, speaker_map(spk_cfg))
    s2_cfg = _cfg(s5_data, "round2_s2", s5_data["labels"])
    s2 = build_datamodule(s2_cfg, speaker_map(s2_cfg))
    assert torch.equal(rng, torch.get_rng_state())
    assert speakers == speaker_map(spk_cfg)
    for split in ("trainset", "validset"):
        a_set, b_set, c_set = (getattr(dm, split) for dm in (s5, spk, s2))
        stressed, unknown = 0, {}
        for i in range(len(a_set)):
            assert len({ds.filepaths_and_text[i]["id"] for ds in (a_set, b_set, c_set)}) == 1  # the same order
            a, b, c = a_set[i], b_set[i], c_set[i]
            assert a["x"].dtype == b["x"].dtype and a["x"].numpy().tobytes() == b["x"].numpy().tobytes()
            assert torch.equal(a["y"], b["y"]) and a["spk"] == b["spk"]
            assert torch.equal(a["x"], c["x"]) and torch.equal(a["stress"], c["stress"])
            stressed += bool(a["stress"].any())
            unknown[a_set.filepaths_and_text[i]["id"]] = int((a["stress"] == 3).sum())
        assert stressed == len(a_set)
        assert unknown["u3"] > 0 and unknown["u1"] == unknown["u2"] == 0  # the OOV row is unknown, the others labelled
    assert torch.equal(rng, torch.get_rng_state())


def test_p3_the_sidecar_is_checked_against_the_dp_embedding_rows(s5_data):
    from ro_tts_frontend.s2_labels import StressLabelStore

    c = _cfg(s5_data, "round2_s5", s5_data["labels"])
    assert (c.model.n_stress, c.model.dp_stress.n) == (0, 4)
    store = StressLabelStore.load(s5_data["sidecar"], s5_data["sha"])
    MatchaAdapter(c, speakers=speaker_map(c), stress_labels=store)  # accepted: 4 ids, 4 DP embedding rows
    three = c.model.dp_stress.model_copy(update={"n": 3})  # a pre-A15 3-row DP embedding (the config refuses n 3)
    bad = c.model_copy(update={"model": c.model.model_copy(update={"dp_stress": three})})
    with pytest.raises(StressLabelsError, match="has 4 stress ids.*has 3 rows"):
        MatchaAdapter(bad, speakers=speaker_map(c), stress_labels=store)


def test_p3_a_missing_sidecar_is_refused(s5_data, tmp_path):
    with pytest.raises(ValidationError, match=r"needs data.stress_labels=.*A4"):
        _cfg(s5_data, "round2_s5")
    gone = _cfg(s5_data, "round2_s5", f"data.stress_labels={{sidecar:'{tmp_path / 'gone.jsonl'}',sha256:'{SHA}'}}")
    with pytest.raises(FileNotFoundError):
        build_datamodule(gone, speaker_map(gone))
    partial = tmp_path / "partial.jsonl"
    sha = write_test_sidecar(s5_data["rows"][:2], partial, s5_data["lex"])
    cfg = _cfg(s5_data, "round2_s5", f"data.stress_labels={{sidecar:'{partial}',sha256:'{sha}'}}")
    with pytest.raises(StressLabelsError, match=r"not in .*\['u3'\]"):
        build_datamodule(cfg, speaker_map(cfg))


# --- config ----------------------------------------------------------------------------------------------------


def test_round2_s5_is_round1_spk_plus_dp_stress():
    s5, spk = load("experiment=round2_s5", LABELS), load("experiment=round1_spk")
    a, b = s5.model_dump(mode="json", by_alias=True), spk.model_dump(mode="json", by_alias=True)
    assert (a["arm"], a["round"], a["run_name"]) == ("round2_s5", "round2", "round2-s5")
    assert a["model"]["dp_stress"] == {"n": 4, "dim": 64} and a["model"]["n_stress"] == 0
    assert (a["model"]["n_spks"], a["data"]["stress_mode"]) == (16, "factorised")
    assert a["data"]["stress_labels"] == {"sidecar": "/store/stress/labels.jsonl", "sha256": SHA}
    assert s5.engine.experiment == "round2-matcha"
    assert s5.engine.run_dir == "/store/runs/matcha/round2-s5/seed-1234"
    for d in (a, b):
        for k in ("arm", "round", "run_name", "run_label", "tags"):
            d.pop(k)
        d["model"].pop("dp_stress", None)
        d["data"].pop("stress_labels", None)
        d["data"].pop("stress_mode")
        for k in ("experiment", "run_dir", "run_uid", "run_name"):
            d["engine"].pop(k)
    assert a == b
    ident = s5.identity_config(speakers_for("round2_s5").state())
    assert ident["model"]["dp_stress"] == {"n": 4, "dim": 64} and ident["stress_labels_sha256"] == SHA


@pytest.mark.parametrize("arm", ["round1", "round1_marks", "round1_spk", "round2_s2"])
def test_default_arms_have_no_dp_stress_key(arm):
    c = load(f"experiment={arm}", *([LABELS] if arm == "round2_s2" else []))
    assert "dp_stress" not in c.model_dump(mode="json", by_alias=True)["model"]
    assert "dp_stress" not in c.identity_config()["model"]


B1_DATA = (
    "data.word_features.zscore_stats=" + "a" * 64, "data.word_features.cache_key=" + "b" * 64,
    "data.word_features.train_shard=/tmp/none.safetensors", "data.word_features.valid_shard=/tmp/none.safetensors",
)  # fmt: skip


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["experiment=round2_s5"], "needs data.stress_labels"),
        (["experiment=round2_s5", LABELS, "model.dp_stress=null"], "needs model.dp_stress"),
        (["experiment=round2_s5", LABELS, "model.n_stress=4"], "n_stress must be 0"),
        (["experiment=round2_s5", LABELS, "data.stress_mode=none"], "doesn't match data.stress_mode"),
        (["experiment=round2_s5", LABELS, "data.n_spks=1"], "n_spks"),
        (["experiment=round2_s5", LABELS, "model.dp_stress.n=3"], "dp_stress.n"),  # the pre-A15 3 ids
        (["experiment=round2_s5", LABELS, "model.dp_stress.dim=0"], "dp_stress.dim"),
        (["experiment=round2_s5", LABELS, "+model.dp_stress.bias=true"], "dp_stress.bias"),
        (["experiment=round1_spk", "model.dp_stress={n:4,dim:64}"], "takes no model.dp_stress"),
        (["experiment=round2_s2", LABELS, "model.dp_stress={n:4,dim:64}"], "takes no model.dp_stress"),
        (["experiment=h31_b1", *B1_DATA, "arm=round2_s5", "model.dp_stress={n:4,dim:64}", "data.stress_mode=factorised",
          LABELS], "not both"),
        (["experiment=round2_s5", HATCH], r"tests and gates only.*MLflow-tracked"),
        (["experiment=round2_s5", LABELS, HATCH, UNTRACKED], "exclusive"),
    ],
)
def test_s5_config_refusals(overrides, match):
    with pytest.raises(ValidationError, match=match):
        load(*overrides)


def test_the_hatch_works_for_s5_as_for_s2():
    c = load("experiment=round2_s5", HATCH, UNTRACKED)
    assert c.data.stress_labels_source == ESPEAK_LEGACY and c.model.dp_stress is not None


def test_dp_stress_seed_is_a_fixed_function_of_the_run_seed():
    assert dp_stress_seed(1) == dp_stress_seed(1) != dp_stress_seed(2)
    assert 0 <= dp_stress_seed(1) < 2**63


def test_s5_export_state_records_the_labeller(s5_data):
    from ro_tts_frontend.s2_labels import StressLabelStore

    c = _cfg(s5_data, "round2_s5", s5_data["labels"])
    store = StressLabelStore.load(s5_data["sidecar"], s5_data["sha"])
    fe = MatchaAdapter(c, speakers=speaker_map(c), stress_labels=store).export_state()["frontend"]
    assert fe["stress_labeller"] == store.export_state() and fe["stress_mode"] == "factorised"


# --- model refusals --------------------------------------------------------------------------------------------


def test_model_refusals():
    _, s5, _ = build("round2_s5")
    _, spk, _ = build("round1_spk")
    batch = ragged_batch()
    x, xl, sp = batch["x"], batch["x_lengths"], s5.spk_emb(batch["spks"])
    ids = stress_ids(batch)
    with pytest.raises(ValueError, match="needs per-token stress ids"):
        s5.encoder(x, xl, sp)
    with pytest.raises(ValueError, match="needs per-token stress ids"):
        s5.synthesise(x, xl, n_timesteps=2, spks=batch["spks"], generator=torch.Generator().manual_seed(1))
    with pytest.raises(ValueError, match="not the encoder"):
        s5.encoder(x, xl, sp, ids, dp_stress=ids)
    with pytest.raises(ValueError, match="no duration-predictor stress"):
        spk.encoder(x, xl, sp, dp_stress=ids)
    dp = DurationPredictor(8, 16, 3, 0.0, extra_channels=4)
    h, mask = torch.zeros(1, 8, 5), torch.ones(1, 1, 5)
    with pytest.raises(ValueError, match="takes 4 extra input channels; got none"):
        dp(h, mask)
    with pytest.raises(ValueError, match="takes 0 extra input channels"):
        DurationPredictor(8, 16, 3, 0.0)(h, mask, torch.zeros(1, 4, 5))


def test_dp_stress_embedding_draws_no_global_random_numbers():
    torch.manual_seed(3)
    before = torch.get_rng_state()
    emb = dp_stress_embedding(3, 64, 17)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(emb.weight, dp_stress_embedding(3, 64, 17).weight)
    with torch.device("meta"):  # MatchaAdapter.check_init builds a shell on the meta device
        assert dp_stress_embedding(3, 64, 17).weight.shape == (3, 64)


def test_check_init_shell_loads_an_s5_state():
    """check_init's meta-device dry run loads an S5 model's weights strictly (S5 keys included)."""
    c, model, _ = build("round2_s5")
    MatchaAdapter(c, speakers=speakers_for("round2_s5"))._base_weights({"model": model.state_dict()})
    with torch.device("meta"):
        shell = MatchaAdapter(c, speakers=speakers_for("round2_s5")).build_model()
    shell.load_state_dict(model.state_dict(), assign=True)
