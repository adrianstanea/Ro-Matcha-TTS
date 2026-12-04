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
  gives the same mel bit for bit; a bad override refuses the whole request before any item is synthesised.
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
from matcha.backend import MatchaBackend  # noqa: E402
from matcha.train_engine import load_config  # noqa: E402
from ro_tts_infer.backend import item_seed  # noqa: E402
from ro_tts_infer.contracts import SamplingSpec, StressTarget, SynthItem  # noqa: E402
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
    "factorised": ["experiment=round1", "data.stress_mode=factorised", "model.n_stress=3"],
    "round1_spk": ["experiment=round1_spk", f"data.n_spks={N_SPK}"],
}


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


def make_export(root: Path, variant: str) -> Path:
    """A genuine ro_tts.export/1 file: matcha.train_engine, tiny dims, 2 steps on 4 real round1 rows, CPU fp32."""
    rows = _val_rows()
    if variant == "round1_spk":  # one row from each of N_SPK speakers, so the map has N_SPK ids
        by_spk = defaultdict(list)
        for r in rows:
            by_spk[r["speaker"]].append(r)
        rows = [by_spk[s][0] for s in sorted(by_spk)[:N_SPK]]
    else:
        rows = rows[:4]
    train = root / "train.jsonl"
    _write(train, rows)
    overrides = [
        *VARIANTS[variant], "seed=3", f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}",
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
    summary = check_backend(MatchaBackend, exports[variant], check_stress=True)
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
    assert (summary["speaker"] is None) == (variant != "round1_spk")


@needs_manifest
@pytest.mark.parametrize("variant", ["factorised", "round1_spk"])
def test_backend_noise_and_normalisation(exports, variant):
    b = MatchaBackend()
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

    b = MatchaBackend()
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
    with pytest.raises(ValueError, match="no speaker ids"):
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
    with pytest.raises(ValueError, match="is row"):
        list(spk.synthesise([SynthItem("a", "Bună.", speaker_id=spk.export.speaker_ids[a], speaker=c)], SAMPLING))
    with pytest.raises(ValueError, match="needs speaker_id"):
        list(spk.synthesise([SynthItem("a", "Bună.")], SAMPLING))
    (by_code,) = spk.synthesise([SynthItem("a", "Bună.", speaker=a)], SAMPLING)
    (by_row,) = spk.synthesise([SynthItem("a", "Bună.", speaker_id=spk.export.speaker_ids[a])], SAMPLING)
    assert np.array_equal(by_code.mel, by_row.mel)


JOACA = "Copiii se joacă în parc."
JOA_CA = ("joa", "că")


@needs_manifest
@pytest.mark.parametrize("variant", ["round1", "round1_spk"])
def test_none_export_refuses_any_stress_override(exports, variant):
    b = MatchaBackend()
    b.load(exports[variant], device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[0] if b.export.n_spks > 1 else None
    row = b.export.speaker_row(code)
    for override in ((StressTarget("joacă", JOA_CA, 1),), ()):
        item = SynthItem("s", JOACA, speaker_id=row, speaker=code, stress_override=override)
        with pytest.raises(ValueError, match="stress_mode='none'"):
            list(b.synthesise([item], SAMPLING))


@needs_manifest
@pytest.mark.parametrize("variant", ["round1_marks", "factorised"])
def test_stress_override_path(exports, variant):
    b = MatchaBackend()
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
    # a bad override anywhere refuses the request before any item is synthesised
    bad = SynthItem("t", JOACA, stress_override=(StressTarget("joacă", ("jo", "a", "că"), 2),))
    outputs = b.synthesise([plain, bad], SAMPLING)
    with pytest.raises(ValueError, match="one nucleus"):
        next(outputs)
    missing = SynthItem("t", JOACA, stress_override=(StressTarget("joc", ("joc",), 1),))
    with pytest.raises(ValueError, match="not in the text"):
        list(b.synthesise([plain, missing], SAMPLING))
