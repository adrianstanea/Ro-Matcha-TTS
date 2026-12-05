"""M4b synthesis backend (``matcha.backend.MatchaBackend``) against ro_tts_infer's conformance kit.

CRITERIA (fixed before the backend was first run):

- Default inference unchanged: ``MatchaTTS.synthesise`` without a generator draws only ``randn_like(mu_y)``
  from the global RNG (the RNG state afterwards equals that of one such draw on a tensor of mu_y's shape and
  layout: the Euler solver draws nothing) and is deterministic under a fixed global seed. (Bitwise equality
  with the pre-change commit ca4cbf4 was checked once on staria, outside this suite.)
- Generator path: the global RNG is untouched; the same generator seed gives the same mel, another seed
  another mel (the encoder output doesn't depend on it). No engine or data needed.
- Conformance: ``ro_tts_infer.testing.check_backend`` passes on genuine ``ro_tts.export/1`` files written by
  the engine (tiny dims, 2 steps on real round1 rows, CPU, fp32) for stress modes none, marks and factorised
  and for the round1_spk arm.
- Seeding and normalisation: the backend's mel equals ``synthesise(generator=Generator().manual_seed(
  item_seed(seed, item_id)))["decoder_outputs"] * std + mean`` with the export's ``mel_normalisation``, which
  also equals the model's own ``synthesise(...)["mel"]`` (Matcha's ``denormalize``), bit for bit.
- Text path: for real round1 manifest rows, ``backend.encode(row["text"])`` gives the tokens and stress ids
  that the training dataset (``TextMelDataset.get_datapoint``) builds from the frozen manifest phonemes, for
  every stress mode; factorised stress ids are not all zero.
- Refusals: dtype float16, an unknown solver / missing nfe / missing temperature / unsupported sampling
  fields, another frontend version, an unknown stress_mode, normalisation that disagrees with the model's
  buffers, a speaker on a single-speaker export, a speaker code that disagrees with speaker_id.
- H2.1 oracle stress (``SynthItem.stress_override``, added after M4b): ``check_backend(..., check_stress=True)``
  passes for every variant (a ``none`` export refuses any override; marks/factorised: moving the stress of
  *joacă* changes the mel and a syllable mismatch is refused). An override that equals espeak-ng's own stress
  gives the same mel bit for bit.
- Per-item refusals (``ro_tts_infer.backend.ItemRefused``, a ValueError; agreed with the evaluation lane
  2026-12-04, replacing "a bad override refuses the whole request"): an oracle refusal
  (``ro_tts_frontend.oracle.StressOverrideRefused``, kept as ``__cause__``) and every speaker refusal (any
  speaker on a single-speaker export, a foreign or out-of-range ``speaker_id``, an unknown code, a code/id
  mismatch) raise ``ItemRefused``; other errors (a missing speaker on a speaker-id export, a plain ValueError or
  RuntimeError from encoding) are not converted. Items are validated one at a time: for a list, the items
  before a refused one are yielded and the ones after it are never encoded. Through ``ro_tts_infer.run.
  run_request``, a request with one good and one refused item writes one output and records one refusal in
  synth.json, without aborting; the good item's mel equals that of a request with it alone.
- S2 on A4′ labels (research/26 A4 and A15, added with contract/s2-labels, A4′ since contract/a4prime): the
  ``factorised`` export above uses the
  tests-only ``espeak_legacy`` hatch (espeak-ng's stress, as before A4). A round2_s2 export trained on a synthetic
  A4′ sidecar records ``frontend.stress_labeller`` = the sidecar's ``{id, sha256, header}``; ``load`` refuses it
  without a labeller, with a labeller whose RoLEX, a4p-words id or espeak-ng version differs, with
  ``stress_labeller`` and the config disagreeing (removed, or another sha256), and with a 3-row stress table; a
  labeller is refused for an export without A4′ labels. A15 b: words the synthetic RoLEX lacks encode with the
  unknown id 3 and synthesise. With the
  matching labeller, ``encode(text)`` gives exactly the tokens and stress ids the training dataset builds from
  the sidecar for the training rows (tokens equal to espeak-ng's path, stress ids following the labels), an
  oracle override still moves the target word's stress, and ``check_backend(..., check_stress=True)`` passes.
- S2 is a speaker arm (research/26 §3.1: R1-spk plus stress ids; changed with contract/exit-codes, the A4′ export
  was single-speaker before): the round2_s2 A4′ export trains on one row of each of the 16 validation speakers at the
  arm's own ``n_spks`` (16, no override), so it carries ``n_spks`` 16, the 16 ``speaker_ids``, the speaker map and
  ``frontend.stress_labeller``, and ``check_backend`` passes on it with a speaker. (The ``factorised`` variant is
  round1 with S2's stress settings, a single-speaker check of the factorised text path, not the S2 arm.)
- S5 gate P5 (research/35 §2, docs/collab/contract/S5-G1-brief.md "Additions" 1; added with contract/s5): a tiny
  ``round2_s5`` export trained on a synthetic A4′ sidecar records ``model.dp_stress`` in its config and the
  labeller in its frontend; ``check_backend`` passes (``check_stress=False``: a 2-step export's stress weights are
  too small to move a duration across a frame, so the mel check is made below with set weights). For the labeller's
  ids and for oracle overrides, the encoder is called with no encoder stress and the duration predictor gets
  exactly ``encode``'s ids; with the DP's stress weights set nonzero, moving the oracle stress changes the mel, and
  with them zero it changes nothing, bit for bit (stress has no other path). The text path equals the training
  dataset's (tokens R1-spk's, ids the sidecar's). Refused: the export without a labeller, an S5 item without one
  stress id per token, an S5 config without stress ids (stress_mode none) or without ``dp_stress``. R1-spk exports
  are unaffected: tests/test_s5_unchanged.py pins an R1-spk export's weights and mel to the S5 base's (the A4′
  commit). A4′ (research/26 A15 b, added when S5 moved onto contract/a4prime): the DP embedding has the 4 ids, the
  export records ``dp_stress`` ``{n: 4, dim: 64}``, ``load`` checks the labeller's 4 ids against ``dp_stress.n`` (an
  export whose DP embedding has 3 rows is refused), and words the RoLEX lacks reach the DP as the unknown id 3, for
  the labeller's ids and around an oracle target alike, and synthesise.
"""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.adapter import MatchaAdapter  # noqa: E402
from matcha.backend import MatchaBackend, speaker_row  # noqa: E402
from matcha.train_engine import load_config  # noqa: E402
from ro_tts_frontend.oracle import StressOverrideRefused  # noqa: E402
from ro_tts_infer.backend import ItemRefused, item_seed  # noqa: E402
from ro_tts_infer.contracts import (  # noqa: E402
    SamplingSpec,
    StressTarget,
    SynthItem,
    SynthOutput,
    SynthRecord,
    SynthRequest,
)
from ro_tts_infer.export import Export  # noqa: E402
from ro_tts_infer.run import run_request  # noqa: E402
from ro_tts_infer.testing import check_backend  # noqa: E402

VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
# small dims so an engine run on the CPU takes seconds; every other setting is the arm's own
TINY = (
    "model.encoder.encoder_params.n_channels=32", "model.encoder.encoder_params.filter_channels=64",
    "model.encoder.encoder_params.filter_channels_dp=32", "model.encoder.encoder_params.n_layers=1",
    "model.decoder.channels=[32,32]", "model.decoder.attention_head_dim=16", "model.decoder.num_mid_blocks=1",
)  # fmt: skip
N_SPK = 4
SAMPLING = SamplingSpec(seed=7, nfe=4, temperature=0.667)
# name -> overrides; factorised has no experiment of its own yet (round2), so it is round1 with S2's settings
VARIANTS = {
    "round1": ["experiment=round1"],
    "round1_marks": ["experiment=round1_marks"],
    # espeak-ng's own stress through the tests-only hatch (A4 refuses factorised without labels on tracked runs)
    "factorised": [
        "experiment=round1", "data.stress_mode=factorised", "model.n_stress=4",
        "+data.stress_labels_source=espeak_legacy", "engine.experiment=null",
    ],
    "round1_spk": ["experiment=round1_spk", f"data.n_spks={N_SPK}"],
}


LEGACY_VARIANTS = frozenset({"factorised"})  # trained through the hatch: the backend loads them only when allowed


def backend(variant: str, **kwargs) -> MatchaBackend:
    """A backend for ``exports[variant]``: ``allow_legacy_stress`` exactly for the hatch-trained export (S2 review
    I3)."""
    return MatchaBackend(allow_legacy_stress=variant in LEGACY_VARIANTS, **kwargs)


def cfg(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=list(overrides)))


# --- default inference unchanged (no engine, no data) -------------------------------------------------------


def _inputs():
    x = torch.tensor([[0, 40, 0, 61, 0, 12, 0, 70, 0]], dtype=torch.long)
    return x, torch.tensor([x.shape[1]])


def test_default_synthesise_draws_only_randn_like_mu_y_from_the_global_rng():
    torch.manual_seed(0)
    model = MatchaAdapter(cfg("experiment=round1", *TINY)).build_model().eval()
    x, x_lengths = _inputs()

    torch.manual_seed(11)
    out = model.synthesise(x, x_lengths, n_timesteps=3, temperature=0.667)
    after_default = torch.get_rng_state()
    frames = out["decoder_outputs"].shape[2]
    torch.manual_seed(11)
    # z = randn_like(mu_y) * temperature; mu_y is (1, 80, T padded to a multiple of 4), a transposed matmul
    # output, and randn_like keeps that layout (which decides how the CPU generator is consumed)
    torch.randn_like(torch.empty(1, (frames + 3) // 4 * 4, 80).transpose(1, 2))
    assert torch.equal(after_default, torch.get_rng_state()), "the default path draws something besides z"
    torch.manual_seed(11)
    again = model.synthesise(x, x_lengths, n_timesteps=3, temperature=0.667)
    for k in ("encoder_outputs", "decoder_outputs", "attn", "mel", "mel_lengths"):
        assert torch.equal(out[k], again[k]), k


def test_generator_path_leaves_the_global_rng_alone_and_follows_its_seed():
    torch.manual_seed(0)
    model = MatchaAdapter(cfg("experiment=round1", *TINY)).build_model().eval()
    x, x_lengths = _inputs()
    torch.manual_seed(999)
    before = torch.get_rng_state()
    a, b, c = (
        model.synthesise(x, x_lengths, n_timesteps=3, temperature=0.667, generator=torch.Generator().manual_seed(s))
        for s in (5, 5, 6)
    )
    assert torch.equal(before, torch.get_rng_state()), "the generator path consumed the global RNG"
    assert torch.equal(a["mel"], b["mel"]) and torch.equal(a["encoder_outputs"], c["encoder_outputs"])
    assert not torch.equal(a["mel"], c["mel"])


# --- tiny exports through the real engine -------------------------------------------------------------------


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _val_rows():
    return [json.loads(line) for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_rows(variant: str) -> list[dict]:
    """4 real round1 rows; a speaker variant: one row of each of its speakers (round1_spk N_SPK; s2_a4 and s5_a4 16,
    the arm's own)."""
    rows = _val_rows()
    if variant not in ("round1_spk", "s2_a4", "s5_a4"):
        return rows[:4]
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    n = N_SPK if variant == "round1_spk" else 16  # s2_a4, s5_a4: the arm's own n_spks (research/26 §3.1)
    assert len(by_spk) >= n
    return [by_spk[s][0] for s in sorted(by_spk)[:n]]


def make_export(root: Path, variant: str, *extra: str) -> Path:
    """A genuine ro_tts.export/1 file: matcha.train_engine, tiny dims, 2 steps on 4 real round1 rows, CPU fp32.
    ``extra`` replaces the variant's own overrides when given."""
    rows = train_rows(variant)
    train = root / "train.jsonl"
    _write(train, rows)
    overrides = [
        *(extra or VARIANTS[variant]), "seed=3", f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}",
        "data.batch_size=2", "data.num_workers=0", *TINY, "engine.max_steps=2", "engine.log_every=1",
        "engine.validation_every=0", f"run_root={root}", "run_label=run", "engine.mixed_precision=no",
    ]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(
        [sys.executable, "-m", "matcha.train_engine", *overrides],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-6000:]
    run_dir = root / "run" / "seed-3"
    index = json.loads((run_dir / "exports" / "index.json").read_text())
    assert [e["step"] for e in index["exports"]] == [2]
    return run_dir / "exports" / index["exports"][0]["file"]


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    return {v: make_export(tmp_path_factory.mktemp(v), v) for v in VARIANTS}


@needs_manifest
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_check_backend(exports, variant):
    summary = check_backend(lambda: backend(variant), exports[variant], check_stress=True)
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
    assert (summary["speaker"] is None) == (variant != "round1_spk")


@needs_manifest
@pytest.mark.parametrize("variant", ["factorised", "round1_spk"])
def test_backend_noise_and_normalisation(exports, variant):
    b = backend(variant)
    b.load(exports[variant], device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[1] if b.export.n_spks > 1 else None
    row = b.export.speaker_row(code)
    item = SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker_id=row, speaker=code)
    (out,) = b.synthesise([item], SAMPLING)
    tokens, stress = b.encode(item.text)
    ref = b.model.synthesise(
        torch.tensor([tokens]), torch.tensor([len(tokens)]), n_timesteps=4, temperature=0.667,
        spks=None if row is None else torch.tensor([row]), stress=torch.tensor([stress]),
        generator=torch.Generator().manual_seed(item_seed(7, item.item_id)),
    )  # fmt: skip
    norm = b.export.mel_normalisation
    expected = ref["decoder_outputs"][0] * torch.tensor(norm.std) + torch.tensor(norm.mean)
    assert out.failure is None and out.mel.dtype == np.float32
    assert np.array_equal(out.mel, expected.numpy())
    assert np.array_equal(out.mel, ref["mel"][0].numpy())  # Matcha's own denormalize
    assert not np.array_equal(out.mel, ref["decoder_outputs"][0].numpy())


@needs_manifest
@pytest.mark.parametrize("variant", ["round1", "round1_marks", "factorised"])
def test_text_path_matches_the_training_dataset(exports, variant):
    from matcha.data.text_mel_datamodule import TextMelDataset

    b = backend(variant)
    b.load(exports[variant], device="cpu", dtype="float32")
    d = b.cfg.data
    rows = _val_rows()[:4]
    ds = TextMelDataset(VAL, 1, d.cleaners, d.add_blank, stress_mode=d.stress_mode)
    for row in rows:
        point = ds.get_datapoint(row)
        tokens, stress = b.encode(row["text"])
        assert tokens == point["x"].tolist() and stress == point["stress"].tolist(), row["id"]
    if variant == "factorised":
        assert any(any(b.encode(r["text"])[1]) for r in rows), "factorised stress ids are all zero"
    else:
        assert not any(any(b.encode(r["text"])[1]) for r in rows)


@needs_manifest
def test_hatch_trained_export_is_refused_unless_allowed(exports):
    """S2 review I3: an export trained through the espeak_legacy hatch (data.stress_labels_source) is never scored
    by an evaluation: load refuses it unless the backend is built with allow_legacy_stress=True."""
    cfg_ = torch.load(exports["factorised"], weights_only=True)["config"]
    assert cfg_["data"]["stress_labels_source"] == "espeak_legacy"
    with pytest.raises(ValueError, match=r"stress_labels_source=espeak_legacy hatch.*allow_legacy_stress=True"):
        MatchaBackend().load(exports["factorised"], device="cpu", dtype="float32")
    allowed = MatchaBackend(allow_legacy_stress=True)
    allowed.load(exports["factorised"], device="cpu", dtype="float32")
    assert allowed.export.stress_mode == "factorised"
    for variant in ("round1", "round1_marks", "round1_spk"):  # no hatch: loaded without the flag
        MatchaBackend().load(exports[variant], device="cpu", dtype="float32")


def _patched(src: Path, dst: Path, **changes) -> Path:
    state = torch.load(src, weights_only=True)
    for key, value in changes.items():
        state[key] = value
    torch.save(state, dst)
    return dst


@needs_manifest
def test_refusals(exports, tmp_path):
    b = MatchaBackend()
    with pytest.raises(ValueError, match="fp16|float16"):
        b.load(exports["round1"], device="cpu", dtype="float16")
    b.load(exports["round1"], device="cpu", dtype="float32")
    item = SynthItem("a", "Bună ziua.")
    for bad in ({"solver": "dpm2"}, {"nfe": None}, {"temperature": None}, {"top_k": 5}, {"cfg_strength": 2.0}):
        with pytest.raises(ValueError):
            list(b.synthesise([item], SAMPLING.model_copy(update=bad)))
    assert len(list(b.synthesise([item], SAMPLING.model_copy(update={"solver": "euler"})))) == 1
    with pytest.raises(ItemRefused, match="no speaker ids"):
        list(b.synthesise([SynthItem("a", "Bună ziua.", speaker="bas")], SAMPLING))

    src = exports["round1"]
    state = torch.load(src, weights_only=True)
    fe, norm = state["frontend"], state["mel_normalisation"]
    other_version = _patched(src, tmp_path / "v.pt", frontend=fe | {"version": "ro-frontend-2"})
    with pytest.raises(ValueError, match="frontend"):
        MatchaBackend().load(other_version, device="cpu", dtype="float32")
    unknown_mode = _patched(src, tmp_path / "s.pt", frontend=fe | {"stress_mode": "oracle"})
    with pytest.raises(ValueError, match="stress_mode"):
        MatchaBackend().load(unknown_mode, device="cpu", dtype="float32")
    other_stats = _patched(src, tmp_path / "n.pt", mel_normalisation=norm | {"mean": norm["mean"] + 1.0})
    with pytest.raises(ValueError, match="mel_mean"):
        MatchaBackend().load(other_stats, device="cpu", dtype="float32")

    spk = MatchaBackend()
    spk.load(exports["round1_spk"], device="cpu", dtype="float32")
    a, c = sorted(spk.export.speaker_ids)[:2]
    with pytest.raises(ItemRefused, match="is row"):
        list(spk.synthesise([SynthItem("a", "Bună.", speaker_id=spk.export.speaker_ids[a], speaker=c)], SAMPLING))
    with pytest.raises(ItemRefused, match="not in this export"):
        list(spk.synthesise([SynthItem("a", "Bună.", speaker="ZZZ")], SAMPLING))
    with pytest.raises(ItemRefused, match="not a row"):
        list(spk.synthesise([SynthItem("a", "Bună.", speaker_id=N_SPK)], SAMPLING))
    with pytest.raises(ValueError, match="needs speaker_id") as missing:  # a malformed request, not a refusal
        list(spk.synthesise([SynthItem("a", "Bună.")], SAMPLING))
    assert not isinstance(missing.value, ItemRefused)
    (by_code,) = spk.synthesise([SynthItem("a", "Bună.", speaker=a)], SAMPLING)
    (by_row,) = spk.synthesise([SynthItem("a", "Bună.", speaker_id=spk.export.speaker_ids[a])], SAMPLING)
    assert np.array_equal(by_code.mel, by_row.mel)


JOACA = "Copiii se joacă în parc."
JOA_CA = ("joa", "că")


@needs_manifest
@pytest.mark.parametrize("variant", ["round1", "round1_spk"])
def test_none_export_refuses_any_stress_override(exports, variant):
    b = backend(variant)
    b.load(exports[variant], device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[0] if b.export.n_spks > 1 else None
    row = b.export.speaker_row(code)
    for override in ((StressTarget("joacă", JOA_CA, 1),), ()):
        item = SynthItem("s", JOACA, speaker_id=row, speaker=code, stress_override=override)
        with pytest.raises(ItemRefused, match="stress_mode='none'") as refused:
            list(b.synthesise([item], SAMPLING))
        assert isinstance(refused.value.__cause__, StressOverrideRefused)


@needs_manifest
@pytest.mark.parametrize("variant", ["round1_marks", "factorised"])
def test_stress_override_path(exports, variant):
    b = backend(variant)
    b.load(exports[variant], device="cpu", dtype="float32")
    plain = SynthItem("s", JOACA)
    same = SynthItem("s", JOACA, stress_override=(StressTarget("joacă", JOA_CA, 1),))  # espeak-ng's own stress
    moved = SynthItem("s", JOACA, stress_override=(StressTarget("joacă", JOA_CA, 2),))
    (a,), (b_same,), (c,) = (list(b.synthesise([it], SAMPLING)) for it in (plain, same, moved))
    assert np.array_equal(a.mel, b_same.mel)
    assert a.mel.shape != c.mel.shape or not np.array_equal(a.mel, c.mel)
    tokens, stress = b.encode(JOACA)
    moved_tokens, moved_stress = b.encode(JOACA, moved.stress_override)
    if variant == "factorised":  # only the stress ids move
        assert moved_tokens == tokens and moved_stress != stress
    else:  # only the ˈ tokens move
        assert moved_tokens != tokens and len(moved_tokens) == len(tokens) and moved_stress == stress
    # a bad override refuses that item only: the items before it are yielded, then ItemRefused
    bad = SynthItem("t", JOACA, stress_override=(StressTarget("joacă", ("jo", "a", "că"), 2),))
    outputs = b.synthesise([plain, bad, moved], SAMPLING)
    assert np.array_equal(next(outputs).mel, a.mel)
    with pytest.raises(ItemRefused, match="one nucleus") as refused:
        next(outputs)
    assert isinstance(refused.value.__cause__, StressOverrideRefused)
    missing = SynthItem("t", JOACA, stress_override=(StressTarget("joc", ("joc",), 1),))
    with pytest.raises(ItemRefused, match="not in the text"):
        list(b.synthesise([missing], SAMPLING))
    with pytest.raises(StressOverrideRefused, match="not in the text"):  # encode itself raises the oracle's type
        b.encode(JOACA, missing.stress_override)


def _vocode(mel):  # ro_tts_infer's own test vocoder (tests/test_infer.py): any wav of the right length
    return np.tanh(mel.mean(0)).repeat(256).astype(np.float32) * 0.1


@needs_manifest
@pytest.mark.parametrize("why", ["stress", "speaker"])
def test_run_request_records_a_refused_item_and_carries_on(exports, tmp_path, why):
    b = MatchaBackend()
    b.load(exports["round1_marks"], device="cpu", dtype="float32")
    good = SynthItem("good", JOACA, stress_override=(StressTarget("joacă", JOA_CA, 2),))
    if why == "stress":
        bad = SynthItem("bad", JOACA, stress_override=(StressTarget("joacă", ("jo", "a", "că"), 2),))
    else:
        bad = SynthItem("bad", JOACA, speaker="bas")  # a speaker on a single-speaker export
    out = tmp_path / "req"
    request = SynthRequest(
        model=None, backend="matcha", items="test", items_sha256="0" * 64, sampling=SAMPLING, vocoder=None,
        out_dir=str(out),
    )  # fmt: skip
    rec = run_request(b, [bad, good], request, code_commit="c", image_id="i", device="cpu", vocode=_vocode)

    assert rec.n_items == 1 and rec.failures == {} and list(rec.refused) == ["bad"]
    assert ("one nucleus" if why == "stress" else "no speaker ids") in rec.refused["bad"]
    assert SynthRecord.model_validate_json((out / "synth.json").read_text()).refused == rec.refused
    rows = [json.loads(line) for line in (out / "items.jsonl").read_text().splitlines()]
    assert [r["item_id"] for r in rows] == ["good"] and rows[0]["n_samples"] > 0
    assert sorted(p.name for p in (out / "audio").iterdir()) == ["good.wav"]
    assert sorted(p.name for p in (out / "mels").iterdir()) == ["good.npy"]
    (alone,) = b.synthesise([good], SAMPLING)  # the refusal changed nothing for the good item
    assert np.array_equal(np.load(out / "mels" / "good.npy"), alone.mel)


# --- per-item refusals without an export (no manifest needed) ------------------------------------------------


def _export(n_spks, speaker_ids=None):
    return Export(
        Path("x.pt"), "0" * 64, 0, {}, {}, "ro-frontend-1", "marks", None, n_spks, speaker_ids or {}, None, {}
    )


MONO, MULTI = _export(1), _export(3, {"bas": 0, "cau": 1, "dcs": 2})


@pytest.mark.parametrize(
    ("export", "item", "match"),
    [
        (MONO, SynthItem("a", "x", speaker="bas"), "no speaker ids"),
        (MONO, SynthItem("a", "x", speaker_id=0), "no speaker ids"),
        (MULTI, SynthItem("a", "x", speaker_id=3), "not a row"),
        (MULTI, SynthItem("a", "x", speaker_id=-1), "not a row"),
        (MULTI, SynthItem("a", "x", speaker_id=True), "not a row"),
        (MULTI, SynthItem("a", "x", speaker_id="1"), "not a row"),
        (MULTI, SynthItem("a", "x", speaker="zzz"), "not in this export"),
        (MULTI, SynthItem("a", "x", speaker_id=0, speaker="zzz"), "not in this export"),
        (MULTI, SynthItem("a", "x", speaker_id=0, speaker="cau"), "is row 1, not speaker_id 0"),
    ],
)
def test_speaker_refusals_are_item_refusals(export, item, match):
    with pytest.raises(ItemRefused, match=match) as refused:
        speaker_row(export, item)
    assert isinstance(refused.value, ValueError)


def test_valid_speakers_and_a_missing_speaker():
    assert speaker_row(MONO, SynthItem("a", "x")) is None
    assert speaker_row(MULTI, SynthItem("a", "x", speaker="cau")) == 1
    assert speaker_row(MULTI, SynthItem("a", "x", speaker_id=2)) == 2
    assert speaker_row(MULTI, SynthItem("a", "x", speaker_id=1, speaker="cau")) == 1
    with pytest.raises(ValueError, match="needs speaker_id") as missing:
        speaker_row(MULTI, SynthItem("a", "x"))
    assert not isinstance(missing.value, ItemRefused)


class _Stubbed(MatchaBackend):
    """``synthesise`` with ``encode`` and ``_one`` stubbed (no model): ``errors`` maps a text to what encode raises."""

    def __init__(self, errors):
        super().__init__()
        self.model, self.export, self.errors, self.encoded = object(), MONO, errors, []

    def encode(self, text, stress_override=None):
        self.encoded.append(text)
        if text in self.errors:
            raise self.errors[text]
        return [1], [0]

    def _one(self, item, row, enc, sampling):
        return SynthOutput(item.item_id, np.zeros((80, 3), np.float32), None, 3)


def _texts(*texts):
    return [SynthItem(f"i{k}", t) for k, t in enumerate(texts)]


def test_an_oracle_refusal_becomes_an_item_refusal_after_the_earlier_items():
    cause = StressOverrideRefused("'joacă': syllables split espeak-ng's one nucleus")
    b = _Stubbed({"bad": cause})
    outputs = b.synthesise(_texts("ok", "bad", "later"), SAMPLING)
    assert next(outputs).item_id == "i0"
    with pytest.raises(ItemRefused, match="one nucleus") as refused:
        next(outputs)
    assert refused.value.__cause__ is cause and str(refused.value) == str(cause)
    assert b.encoded == ["ok", "bad"]  # the item after the refused one was never touched


@pytest.mark.parametrize("error", [ValueError("a bug"), RuntimeError("a bug"), KeyError("a bug")])
def test_other_encode_errors_are_not_refusals(error):
    with pytest.raises(type(error)) as raised:
        list(_Stubbed({"x": error}).synthesise(_texts("x"), SAMPLING))
    assert raised.value is error and not isinstance(raised.value, ItemRefused)


def test_run_request_records_the_refusal_and_aborts_on_a_bug(tmp_path):
    def request(name):
        return SynthRequest(
            model=None, backend="matcha", items="test", items_sha256="0" * 64, sampling=SAMPLING, vocoder=None,
            out_dir=str(tmp_path / name),
        )  # fmt: skip

    b = _Stubbed({"bad": StressOverrideRefused("'joacă': not in the text")})
    rec = run_request(b, _texts("bad", "ok"), request("r"), code_commit="c", image_id="i", device="cpu")
    assert rec.n_items == 1 and rec.refused == {"i0": "'joacă': not in the text"}
    assert [json.loads(line)["item_id"] for line in (tmp_path / "r" / "items.jsonl").read_text().splitlines()] == ["i1"]
    b = _Stubbed({"bad": ValueError("a bug")})
    with pytest.raises(ValueError, match="a bug"):
        run_request(b, _texts("ok", "bad"), request("c"), code_commit="c", image_id="i", device="cpu")
    assert not (tmp_path / "c" / "synth.json").exists()


# --- S2 on A4′ stress labels (research/26 A4, A15) -------------------------------------------------------


@pytest.fixture(scope="module")
def a4(tmp_path_factory):
    """A round2_s2 export trained on a synthetic A4′ sidecar: first-vowel RoLEX over the training rows and the
    oracle text (ro_tts_frontend.testing; no tagger, no espeak-ng stress)."""
    from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar

    root = tmp_path_factory.mktemp("round2_s2_a4")
    rows = train_rows("s2_a4")  # one row of each of the 16 speakers: n_spks 16, the arm's own
    lex = first_vowel_rolex([r["text"] for r in rows] + [JOACA], root / "rolex.txt")
    sidecar = root / "labels.jsonl"
    sha = write_test_sidecar(rows, sidecar, lex)
    labels = f"data.stress_labels={{sidecar:'{sidecar}',sha256:'{sha}'}}"
    path = make_export(root, "s2_a4", "experiment=round2_s2", labels)
    return {"export": path, "lex": lex, "rows": rows, "sidecar": sidecar, "sha": sha, "manifest": root / "train.jsonl"}


def _labeller(lex, phonemizer=None):
    from ro_tts_frontend.s2_labels import StressLabeller

    return StressLabeller(lex, phonemizer=phonemizer)


@needs_manifest
def test_a4_export_records_the_labeller(a4):
    from ro_tts_frontend.s2_labels import StressLabelStore
    from ro_tts_frontend.stress_labels import LABELLER_ID

    raw = torch.load(a4["export"], weights_only=True)
    meta = raw["frontend"]["stress_labeller"]
    assert meta == StressLabelStore.load(a4["sidecar"], a4["sha"]).export_state()
    assert meta["id"] == LABELLER_ID and meta["sha256"] == a4["sha"]
    assert raw["config"]["data"]["stress_labels"] == {"sidecar": str(a4["sidecar"]), "sha256": a4["sha"]}
    assert "stress_labels_source" not in raw["config"]["data"]
    # research/26 §3.1: the S2 export is a 16-speaker R1-spk export plus the stress table and the labeller
    speakers = sorted({r["speaker"] for r in a4["rows"]})
    assert raw["config"]["arm"] == "round2_s2" and raw["n_spks"] == 16 == raw["config"]["data"]["n_spks"]
    assert raw["speaker_ids"] == {s: i for i, s in enumerate(speakers)} and raw["speaker_map"]["adapt_speaker"] is None
    assert raw["model"]["spk_emb.weight"].shape[0] == 16 and raw["model"]["encoder.stress_emb.weight"].shape[0] == 4


@needs_manifest
def test_a4_export_refuses_a_missing_or_mismatched_labeller(a4, exports, tmp_path):
    from ro_tts_frontend.testing import first_vowel_rolex

    path = a4["export"]
    with pytest.raises(ValueError, match="StressLabeller"):
        MatchaBackend().load(path, device="cpu", dtype="float32")
    other = first_vowel_rolex(["Altă casă."], tmp_path / "other.txt")
    with pytest.raises(ValueError, match="rolex_sha256"):
        MatchaBackend(stress_labeller=_labeller(other)).load(path, device="cpu", dtype="float32")

    class OtherEspeak:  # another espeak-ng version than the export's sidecar header records (None)
        @staticmethod
        def version():
            return (9, 9, 9)

    with pytest.raises(ValueError, match="espeak_version"):
        MatchaBackend(stress_labeller=_labeller(a4["lex"], OtherEspeak())).load(path, device="cpu", dtype="float32")
    meta = torch.load(path, weights_only=True)["frontend"]
    other_words = meta["stress_labeller"] | {
        "header": meta["stress_labeller"]["header"] | {"a4p_words_id": "a4p-words/0@x"}
    }
    patched = _patched(path, tmp_path / "w.pt", frontend=meta | {"stress_labeller": other_words})
    with pytest.raises(ValueError, match="a4p_words_id"):
        MatchaBackend(stress_labeller=_labeller(a4["lex"])).load(patched, device="cpu", dtype="float32")
    with pytest.raises(ValueError, match="not trained on A4′"):  # espeak-ng stress: no labeller wanted
        backend("factorised", stress_labeller=_labeller(a4["lex"])).load(
            exports["factorised"], device="cpu", dtype="float32"
        )
    fe = torch.load(path, weights_only=True)["frontend"]
    dropped = _patched(path, tmp_path / "d.pt", frontend={k: v for k, v in fe.items() if k != "stress_labeller"})
    with pytest.raises(ValueError, match="disagree"):
        MatchaBackend(stress_labeller=_labeller(a4["lex"])).load(dropped, device="cpu", dtype="float32")
    resha = _patched(path, tmp_path / "r.pt", frontend=fe | {"stress_labeller": fe["stress_labeller"] | {"sha256": "1" * 64}})
    with pytest.raises(ValueError, match="the config's sidecar"):
        MatchaBackend(stress_labeller=_labeller(a4["lex"])).load(resha, device="cpu", dtype="float32")


@needs_manifest
def test_a4_text_path_matches_the_training_dataset(a4, exports):
    from matcha.data.text_mel_datamodule import TextMelDataset
    from ro_tts_frontend.s2_labels import StressLabelStore

    b = MatchaBackend(stress_labeller=_labeller(a4["lex"]))
    b.load(a4["export"], device="cpu", dtype="float32")
    legacy = backend("factorised")
    legacy.load(exports["factorised"], device="cpu", dtype="float32")
    d = b.cfg.data
    store = StressLabelStore.load(a4["sidecar"], a4["sha"])
    man = a4["manifest"]  # the 4 training rows (the sidecar labels those only)
    ds = TextMelDataset(man, 1, d.cleaners, d.add_blank, stress_mode="factorised", stress_labels=store)
    espeak = TextMelDataset(man, 1, d.cleaners, d.add_blank, stress_mode="factorised")
    moved = 0
    for row in a4["rows"]:
        point, ref = ds.get_datapoint(row), espeak.get_datapoint(row)
        tokens, stress = b.encode(row["text"])
        assert tokens == point["x"].tolist() == ref["x"].tolist() and stress == point["stress"].tolist(), row["id"]
        assert legacy.encode(row["text"]) == (ref["x"].tolist(), ref["stress"].tolist())
        moved += stress != ref["stress"].tolist()
    assert moved, "the first-vowel labels moved no stress id: the test can't tell labels from espeak-ng"


@needs_manifest
def test_a4_oracle_override_and_conformance(a4):
    b = MatchaBackend(stress_labeller=_labeller(a4["lex"]))
    b.load(a4["export"], device="cpu", dtype="float32")
    tokens, stress = b.encode(JOACA)
    first = b.encode(JOACA, (StressTarget("joacă", JOA_CA, 1),))  # the label's syllable (first vowel)
    second = b.encode(JOACA, (StressTarget("joacă", JOA_CA, 2),))
    assert first == (tokens, stress)
    assert second[0] == tokens and second[1] != stress  # the oracle wins on its target word
    summary = check_backend(lambda: MatchaBackend(stress_labeller=_labeller(a4["lex"])), a4["export"], check_stress=True)
    assert summary["items"] == 3 and summary["speaker"] is not None  # a speaker-id export (research/26 §3.1)



@needs_manifest
def test_a4_unknown_words_get_id_3_and_synthesise(a4):
    """A15 b: words the RoLEX can't stress (here OOV) encode with the unknown id 3, which the 4-row stress table
    takes at inference without an error; an oracle target that is OOV keeps the oracle's stress, not 3."""
    b = MatchaBackend(stress_labeller=_labeller(a4["lex"]))
    b.load(a4["export"], device="cpu", dtype="float32")
    text = "Zuluma bapera tikalo parc."  # invented words: not in the synthetic RoLEX (parc is)
    tokens, stress = b.encode(text)
    assert len(tokens) == len(stress) and stress.count(3) >= 4 and max(stress) == 3
    code = sorted(b.export.speaker_ids)[0]
    (out,) = b.synthesise([SynthItem("u", text, speaker_id=b.export.speaker_row(code), speaker=code)], SAMPLING)
    assert out.failure is None and np.isfinite(out.mel).all()
    _, target = b.encode(text, (StressTarget("bapera", ("ba", "pe", "ra"), 2),))
    assert target != stress and target.count(3) < stress.count(3) and 1 in target


@needs_manifest
def test_a_pre_a15_s2_export_is_refused(a4, tmp_path):
    """A round2_s2 export with a 3-row stress table (before A15) is refused: its config no longer validates."""
    raw = torch.load(a4["export"], weights_only=True)
    cfg = raw["config"] | {"model": raw["config"]["model"] | {"n_stress": 3}}
    old = _patched(a4["export"], tmp_path / "old.pt", config=cfg)
    with pytest.raises(ValueError, match="n_stress"):
        MatchaBackend(stress_labeller=_labeller(a4["lex"])).load(old, device="cpu", dtype="float32")


# --- S5: stress ids into the duration predictor only (gate P5) -------------------------------------------------


@pytest.fixture(scope="module")
def s5(tmp_path_factory):
    """A round2_s5 export trained on a synthetic A4′ sidecar over its training rows (and the oracle text); a speaker
    arm at its own n_spks (16): one row of each of the 16 validation speakers."""
    from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar

    root = tmp_path_factory.mktemp("round2_s5")
    rows = train_rows("s5_a4")  # one row of each of the 16 speakers: n_spks 16, the arm's own
    lex = first_vowel_rolex([r["text"] for r in rows] + [JOACA], root / "rolex.txt")
    sidecar = root / "labels.jsonl"
    sha = write_test_sidecar(rows, sidecar, lex)
    labels = f"data.stress_labels={{sidecar:'{sidecar}',sha256:'{sha}'}}"
    path = make_export(root, "s5_a4", "experiment=round2_s5", labels)
    return {"export": path, "lex": lex, "rows": rows, "sidecar": sidecar, "sha": sha, "manifest": root / "train.jsonl"}


def _s5_backend(s5) -> MatchaBackend:
    b = MatchaBackend(stress_labeller=_labeller(s5["lex"]))
    b.load(s5["export"], device="cpu", dtype="float32")
    return b


def _spy_encoder(b) -> list:
    """Record every (encoder stress, duration-predictor stress) the model's text encoder is called with."""
    calls, forward = [], b.model.encoder.forward

    def spy(x, x_lengths, spks=None, stress=None, word_feats=None, word_idx=None, dp_stress=None):
        calls.append((stress, None if dp_stress is None else dp_stress.tolist()))
        return forward(x, x_lengths, spks, stress, word_feats, word_idx, dp_stress=dp_stress)

    b.model.encoder.forward = spy
    return calls


@needs_manifest
def test_s5_export_records_dp_stress_and_the_labeller(s5):
    from ro_tts_frontend.s2_labels import StressLabelStore

    raw = torch.load(s5["export"], weights_only=True)
    assert raw["config"]["arm"] == "round2_s5" and raw["config"]["model"]["dp_stress"] == {"n": 4, "dim": 64}
    assert raw["config"]["model"]["n_stress"] == 0 and raw["frontend"]["stress_mode"] == "factorised"
    assert raw["frontend"]["stress_labeller"] == StressLabelStore.load(s5["sidecar"], s5["sha"]).export_state()
    weights = raw["model"]
    assert weights["encoder.dp_stress_emb.weight"].shape == (4, 64)
    assert raw["n_spks"] == 16 and weights["spk_emb.weight"].shape[0] == 16
    assert weights["encoder.proj_w.conv_1_extra"].any()  # trained 2 steps: no longer zero
    assert not any(k.startswith("encoder.stress_emb") for k in weights)
    summary = check_backend(lambda: MatchaBackend(stress_labeller=_labeller(s5["lex"])), s5["export"])
    assert summary["items"] == 3 and summary["speaker"] is not None


@needs_manifest
def test_s5_ids_go_to_the_duration_predictor_only(s5):
    from ro_tts_frontend import normalize
    from ro_tts_frontend.s2_labels import encode_labelled

    b = _s5_backend(s5)
    calls = _spy_encoder(b)
    code = sorted(b.export.speaker_ids)[0]
    first, second = (StressTarget("joacă", JOA_CA, 1),), (StressTarget("joacă", JOA_CA, 2),)
    for override in (None, first, second):
        item = SynthItem("s", JOACA, speaker=code, stress_override=override)
        (out,) = b.synthesise([item], SAMPLING)
        assert out.failure is None
        tokens, stress = b.encode(JOACA, override)
        assert calls.pop() == (None, [stress])  # no encoder stress; the DP gets encode's ids
    assert calls == []
    labels = b.stress_labeller.labels(JOACA)  # the full-pipeline source: the A4′ labeller's ids
    phonemes = b._phonemizer([normalize(JOACA)])[0]
    enc = encode_labelled(JOACA, phonemes, labels, add_blank=b.cfg.data.add_blank, blank_id=0)
    assert b.encode(JOACA) == (enc.tokens, enc.stress) and any(enc.stress)
    assert b.encode(JOACA, second)[1] != b.encode(JOACA, first)[1]  # the oracle moves the ids


@needs_manifest
def test_s5_moving_the_stress_changes_the_mel_only_through_the_duration_predictor(s5):
    b = _s5_backend(s5)
    code = sorted(b.export.speaker_ids)[0]
    items = [SynthItem("s", JOACA, speaker=code, stress_override=(StressTarget("joacă", JOA_CA, k),)) for k in (1, 2)]
    extra = b.model.encoder.proj_w.conv_1_extra
    with torch.no_grad():
        extra.copy_(torch.randn(extra.shape, generator=torch.Generator().manual_seed(0)))
    a, c = (next(b.synthesise([it], SAMPLING)).mel for it in items)
    assert a.shape != c.shape or not np.array_equal(a, c)
    with torch.no_grad():
        extra.zero_()
    a, c = (next(b.synthesise([it], SAMPLING)).mel for it in items)
    assert np.array_equal(a, c)  # without the DP's stress weights, stress has no path to the output


@needs_manifest
def test_s5_text_path_matches_the_training_dataset(s5):
    from matcha.data.text_mel_datamodule import TextMelDataset
    from ro_tts_frontend.s2_labels import StressLabelStore

    b = _s5_backend(s5)
    d = b.cfg.data
    store = StressLabelStore.load(s5["sidecar"], s5["sha"])
    man = s5["manifest"]
    ds = TextMelDataset(man, 1, d.cleaners, d.add_blank, stress_mode="factorised", stress_labels=store)
    plain = TextMelDataset(man, 1, d.cleaners, d.add_blank, stress_mode="none")  # R1-spk's token stream
    for row in s5["rows"]:
        point, ref = ds.get_datapoint(row), plain.get_datapoint(row)
        tokens, stress = b.encode(row["text"])
        assert tokens == point["x"].tolist() == ref["x"].tolist() and stress == point["stress"].tolist(), row["id"]


@needs_manifest
def test_s5_refusals(s5, tmp_path, monkeypatch):
    path = s5["export"]
    with pytest.raises(ValueError, match="StressLabeller"):
        MatchaBackend().load(path, device="cpu", dtype="float32")
    raw = torch.load(path, weights_only=True)
    cfg_, fe = raw["config"], raw["frontend"]
    no_ids = _patched(
        path, tmp_path / "none.pt", frontend=fe | {"stress_mode": "none"},
        config=cfg_ | {"data": cfg_["data"] | {"stress_mode": "none"}},
    )  # fmt: skip
    with pytest.raises(ValueError, match="doesn't match data.stress_mode"):
        MatchaBackend(stress_labeller=_labeller(s5["lex"])).load(no_ids, device="cpu", dtype="float32")
    model_cfg = {k: v for k, v in cfg_["model"].items() if k != "dp_stress"}
    dropped = _patched(path, tmp_path / "nodp.pt", config=cfg_ | {"model": model_cfg})
    with pytest.raises(ValueError, match="needs model.dp_stress"):
        MatchaBackend(stress_labeller=_labeller(s5["lex"])).load(dropped, device="cpu", dtype="float32")

    b = _s5_backend(s5)
    code = sorted(b.export.speaker_ids)[0]
    item = SynthItem("s", JOACA, speaker=code)
    monkeypatch.setattr(b, "encode", lambda text, stress_override=None: (MatchaBackend.encode(b, text)[0], []))
    with pytest.raises(ValueError, match="needs one stress id per token") as refused:
        list(b.synthesise([item], SAMPLING))
    assert not isinstance(refused.value, ItemRefused)
    tokens, _ = MatchaBackend.encode(b, JOACA)
    with pytest.raises(ValueError, match="needs per-token stress ids"):  # the model itself refuses no ids
        b.model.synthesise(torch.tensor([tokens]), torch.tensor([len(tokens)]), n_timesteps=2,
                           spks=torch.tensor([0]), generator=torch.Generator().manual_seed(1))  # fmt: skip


@needs_manifest
def test_s5_unknown_words_reach_the_duration_predictor_as_id_3(s5):
    """A15 b: words the RoLEX lacks get the unknown id 3, which goes to the DP (only) from both sources, the A4′
    labeller and around an oracle target, and synthesises; the oracle target keeps the oracle's stress."""
    b = _s5_backend(s5)
    calls = _spy_encoder(b)
    code = sorted(b.export.speaker_ids)[0]
    text = "Zuluma bapera tikalo parc."  # invented words: not in the synthetic RoLEX (parc is)
    target = (StressTarget("bapera", ("ba", "pe", "ra"), 2),)
    for override in (None, target):
        tokens, stress = b.encode(text, override)
        assert len(stress) == len(tokens) and 3 in stress
        (out,) = b.synthesise([SynthItem("u", text, speaker=code, stress_override=override)], SAMPLING)
        assert out.failure is None and out.mel.shape[1] > 0 and np.isfinite(out.mel).all()
        assert calls.pop() == (None, [stress])  # the DP gets the ids, 3 included; the encoder gets none
    plain, oracle = b.encode(text)[1], b.encode(text, target)[1]
    assert plain.count(3) >= 4 and oracle.count(3) < plain.count(3) and 1 in oracle


@needs_manifest
def test_s5_load_checks_the_labeller_against_the_dp_embedding_rows(s5):
    """``load`` checks the labeller's 4 ids against ``model.dp_stress.n`` (not ``n_stress``, which S5 keeps at 0): a
    DP embedding of 3 rows (the pre-A15 S5) is refused, whatever the config validator would say."""
    from matcha.backend import check_stress_labeller

    b = _s5_backend(s5)
    assert b.cfg.model.dp_stress.n == 4 and b.cfg.model.n_stress == 0
    three = b.cfg.model.dp_stress.model_copy(update={"n": 3})
    cfg = b.cfg.model_copy(update={"model": b.cfg.model.model_copy(update={"dp_stress": three})})
    meta = torch.load(s5["export"], weights_only=True)["frontend"]["stress_labeller"]
    assert check_stress_labeller(b.cfg, meta, _labeller(s5["lex"])) is True
    with pytest.raises(ValueError, match="has 4 stress ids.*has 3 rows"):
        check_stress_labeller(cfg, meta, _labeller(s5["lex"]))
