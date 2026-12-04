"""H3.1 arm B1, contextual word features (research/32 §1.3 and §8, research/26 A7): pre-registered CPU gates.

CRITERIA (fixed in this file before the word-feature code was written). Features are synthetic: standard-normal
vectors z-scored over all words of the fixture and cast to fp16, in an in-memory store (a real safetensors shard
for the data path and E1). B0 = ``experiment=round1_spk``; B1 = ``experiment=h31_b1`` (``dim: 768``).

- **P1, zero-init B1 = B0 at step 0.**
  - Built after the same ``set_seed``: B1's ``state_dict`` is B0's (same bytes, and B0's key order once the new
    keys are removed) plus exactly two new entries ``encoder.word_proj_mu`` and ``encoder.word_proj_dp``, both
    zero, shape (256, 768); 393,216 new parameters; the global RNG state after building is the same (the
    projections draw nothing).
    *Amended after the first run (2026-12-04):* the criterion first said the two entries come last. A module's
    own parameters precede its submodules' in ``state_dict``, so they come first among the ``encoder.`` keys;
    the key order has no numerical effect (strict loading is by name), so only the order of B0's keys is kept.
  - Train mode, the same batch and global seed, feature dropout 0: the three losses, every shared gradient and
    the RNG state afterwards are bitwise equal to B0's (``torch.equal``).
  - With the pre-registered feature dropout 0.1 the dropout mask draws from the global RNG (accepted by
    research/32 §5.1), so the step-0 loss is not comparable; what stays bitwise equal is the encoder's ``mu`` in
    train mode (the mask is drawn after the encoder stack) and the whole eval-mode synthesis output.
- **P2, gradient routing**, after one backward from the zero init: ``P_mu`` has a nonzero gradient from
  ``prior_loss + diff_loss`` and none from ``dur_loss``; ``P_d`` has a nonzero gradient from ``dur_loss`` and
  none from ``prior_loss + diff_loss``. The parameters reached by ``dur_loss`` are B0's set plus ``P_d`` only: no
  encoder parameter gets a ``dur_loss`` gradient (the duration predictor's input is detached).
- **S1, padding invariance** (tiny B1, nonzero projections, eval mode): filling every padded feature row and
  every padded token index with other values leaves ``mu``, ``logw`` and the per-item duration and prior losses
  bitwise unchanged; padded positions of ``mu``/``logw`` are exactly 0.
- **S2, batch invariance**: for each of 3 items with ragged W and T, ``mu``/``logw`` (valid positions) and the
  per-item duration and prior losses from a batch of 3 equal those from a batch of 1 within rtol = atol = 1e-5
  (batched CPU kernels may order reductions differently; the flow-matching loss is excluded because it draws
  its own noise per batch).
- **Data path**: the collate pads ``word_feats`` to (B, W_max + 1, 768) with row 0 all zero (no word) and every
  row past an item's words zero, and ``word_idx`` to (B, T_max) int64 with 0 in the padding; B0 batches gain no
  key. ``get_datapoint`` loads the item's features by utterance id and refuses a token-length mismatch (stale
  cache) or an index past the item's words. Reading features and collating draws nothing from the torch, Python
  or NumPy RNGs. A safetensors shard round-trips, survives pickling (loader workers) and is refused when its
  cache key differs from the config's.
- **Config**: ``h31_b1`` equals ``round1_spk`` except arm, round, run name, tags and the word-feature blocks.
  Refused: dim > 0 without ``data.word_features`` and the reverse, ``hidden`` other than the encoder output
  width, a fuse other than ``output_add_dp``, unknown keys, the ``marks`` stream, another BERT revision, a layer
  spec other than 9-12 or 5-8. The model refuses features it would ignore (dim 0) and missing features (dim > 0).
- **E1, export round trip** (round1 manifest, tiny dims, 2 engine steps, CPU fp32): the export's config has
  ``dim: 768``; ``read_export`` -> ``MatchaRunConfig`` -> adapter rebuild loads it strictly and every tensor is
  bitwise the export's, ``P_mu`` and ``P_d`` included (nonzero after training). ``MatchaBackend`` refuses the
  export without a feature source and with a store of another dim; with a store keyed by item id its mel equals
  the model's own ``synthesise`` with the same features and generator.

Deferred (not CPU gates): the A/A rerun of a B0 seed on this code over many steps, P4 fp16 on a V100, and D1/D2
cache determinism with real BERT features.
"""

import json
import math
import os
import pickle
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.adapter import MatchaAdapter  # noqa: E402
from matcha.data.text_mel_datamodule import TextMelBatchCollate, TextMelDataset  # noqa: E402
from matcha.data.word_features import (  # noqa: E402
    InMemoryWordFeatureStore,
    SafetensorsWordFeatureStore,
    stack_word_features,
    write_shard,
)
from matcha.models.matcha_tts import mas_log_prior  # noqa: E402
from matcha.train_engine import load_config  # noqa: E402
from matcha.utils import monotonic_align  # noqa: E402
from matcha.utils.model import duration_loss, sequence_mask  # noqa: E402
from ro_tts_data.speakers import SpeakerMap  # noqa: E402

DIM, HIDDEN = 768, 256
SEED = 1
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
CACHE_KEY, ZSTATS = "b" * 64, "a" * 64
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
TINY = (
    "model.encoder.encoder_params.n_channels=32", "model.encoder.encoder_params.filter_channels=64",
    "model.encoder.encoder_params.filter_channels_dp=32", "model.encoder.encoder_params.n_layers=1",
    "model.decoder.channels=[32,32]", "model.decoder.attention_head_dim=16", "model.decoder.num_mid_blocks=1",
)  # fmt: skip
TINY_B1 = (*TINY, "model.word_features.hidden=96")  # 32 channels + 64 speaker dims


def b1_data(shard="/tmp/none.safetensors"):
    return (
        f"data.word_features.zscore_stats={ZSTATS}",
        f"data.word_features.cache_key={CACHE_KEY}",
        f"data.word_features.train_shard={shard}",
        f"data.word_features.valid_shard={shard}",
    )


def cfg(*overrides):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=[f"seed={SEED}", *overrides]))


def smap(n=16):
    return SpeakerMap.build(SPEAKERS[:n], n_spks=n, val_speakers=SPEAKERS[:1])


def build(*overrides, n_spk=16):
    from accelerate.utils import set_seed

    c = cfg(*overrides)
    set_seed(c.seed)
    model = MatchaAdapter(c, speakers=smap(n_spk)).build_model()
    return model, torch.get_rng_state()


def b0(*extra):
    return build("experiment=round1_spk", *extra)


def b1(*extra):
    return build("experiment=h31_b1", *b1_data(), *extra)


# --- synthetic batches ----------------------------------------------------------------------------------------
T_LEN, Y_LEN, N_WORDS = (11, 7, 9), (40, 24, 33), (4, 2, 3)


def features(n_words=N_WORDS, t_len=T_LEN, seed=0):
    """Per item: (feats (W, 768) fp16, z-scored over all words; word_idx (T,) int16, non-decreasing over 1..W)."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(sum(n_words), DIM, generator=g, dtype=torch.float64)
    z = ((raw - raw.mean(0)) / raw.std(0)).to(torch.float16)
    out, start = [], 0
    for w, t in zip(n_words, t_len, strict=True):
        idx = torch.sort(torch.randint(1, w + 1, (t,), generator=g)).values
        idx[: min(w, t)] = torch.arange(1, min(w, t) + 1)  # every word used at least once
        out.append((z[start : start + w], torch.sort(idx).values.to(torch.int16)))
        start += w
    return out


def batch(items=(0, 1, 2), feats=None):
    g = torch.Generator().manual_seed(7)
    x_all = torch.randint(1, 178, (3, max(T_LEN)), generator=g)
    y_all = 2.0 * torch.randn(3, 80, max(Y_LEN), generator=g)
    tl, yl = [T_LEN[i] for i in items], [Y_LEN[i] for i in items]
    x = torch.zeros(len(items), max(tl), dtype=torch.long)
    y = torch.zeros(len(items), 80, max(yl))
    for j, i in enumerate(items):
        x[j, : tl[j]] = x_all[i, : tl[j]]
        y[j, :, : yl[j]] = y_all[i, :, : yl[j]]
    out = {"x": x, "x_lengths": torch.tensor(tl), "y": y, "y_lengths": torch.tensor(yl),
           "spks": torch.tensor([0, 5, 15])[list(items)]}  # fmt: skip
    if feats is not None:
        out["word_feats"], out["word_idx"] = stack_word_features([feats[i] for i in items], max(tl))
    return out


def model_inputs(b):
    keys = ("x", "x_lengths", "y", "y_lengths", "spks", "word_feats", "word_idx")
    return {k: b[k] for k in keys if k in b}


def train_step0(model, b):
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    dur, prior, diff, _ = model(**model_inputs(b))
    (dur + prior + diff).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return [dur.detach(), prior.detach(), diff.detach()], grads, torch.get_rng_state()


def encode_batch(model, b):
    spks = model.spk_emb(b["spks"]) if model.n_spks > 1 else None
    wf = {k: b[k] for k in ("word_feats", "word_idx") if k in b}
    return model.encoder(b["x"], b["x_lengths"], spks, None, **wf)


def per_item_losses(model, b):
    """Eval-mode duration and prior loss of each item, with Matcha's own MAS and loss formulas."""
    with torch.no_grad():
        mu_x, logw, x_mask = encode_batch(model, b)
        y, y_lengths = b["y"], b["y_lengths"]
        y_mask = sequence_mask(y_lengths, y.shape[-1]).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        attn = monotonic_align.maximum_path(mas_log_prior(mu_x, y, 80), attn_mask.squeeze(1))
        logw_ = torch.log(1e-8 + torch.sum(attn.unsqueeze(1), -1)) * x_mask
        mu_y = torch.matmul(attn.transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        out = []
        for i in range(y.shape[0]):
            t, f = int(b["x_lengths"][i]), int(y_lengths[i])
            dur = duration_loss(logw[i : i + 1, :, :t], logw_[i : i + 1, :, :t], b["x_lengths"][i : i + 1])
            prior = torch.sum(0.5 * ((y[i, :, :f] - mu_y[i, :, :f]) ** 2 + math.log(2 * math.pi))) / (f * 80)
            out.append((dur, prior))
    return mu_x, logw, out


def word_params(model):
    return model.encoder.word_proj_mu, model.encoder.word_proj_dp


# --- P1 --------------------------------------------------------------------------------------------------------
def test_p1_zero_init_b1_is_b0_plus_two_zero_matrices():
    m0, rng0 = b0()
    m1, rng1 = b1()
    s0, s1 = m0.state_dict(), m1.state_dict()
    new = ["encoder.word_proj_mu", "encoder.word_proj_dp"]
    assert [k for k in s1 if k not in new] == list(s0) and sorted(set(s1) - set(s0)) == sorted(new)
    assert all(torch.equal(s0[k], s1[k]) and s0[k].dtype == s1[k].dtype for k in s0)
    for k in ("encoder.word_proj_mu", "encoder.word_proj_dp"):
        assert s1[k].shape == (HIDDEN, DIM) and s1[k].dtype == torch.float32 and not s1[k].any()
    n0, n1 = (sum(p.numel() for p in m.parameters()) for m in (m0, m1))
    assert n1 - n0 == 2 * DIM * HIDDEN == 393_216
    assert torch.equal(rng0, rng1), "building B1 drew from the global RNG"


def test_p1_step0_bitwise_without_feature_dropout():
    m0, _ = b0()
    m1, _ = b1("model.word_features.dropout=0.0")
    feats = features()
    l0, g0, r0 = train_step0(m0, batch())
    l1, g1, r1 = train_step0(m1, batch(feats=feats))
    assert all(torch.equal(a, b) for a, b in zip(l0, l1, strict=True)), (l0, l1)
    assert set(g1) - set(g0) == {"encoder.word_proj_mu", "encoder.word_proj_dp"}
    assert [k for k in g0 if not torch.equal(g0[k], g1[k])] == []
    assert torch.equal(r0, r1), "the B1 forward drew from the global RNG"


def test_p1_with_feature_dropout_encoder_mu_and_synthesis_unchanged():
    m0, _ = b0()
    m1, _ = b1()  # dropout 0.1, as pre-registered
    assert m1.encoder.word_dropout == pytest.approx(0.1)
    feats = features()
    b_0, b_1 = batch(), batch(feats=feats)
    m0.train()
    m1.train()
    torch.manual_seed(5)
    mu0 = encode_batch(m0, b_0)[0]
    torch.manual_seed(5)
    mu1 = encode_batch(m1, b_1)[0]
    assert torch.equal(mu0, mu1)
    m0.eval()
    m1.eval()
    kw = {"n_timesteps": 3, "temperature": 0.667}
    o0 = m0.synthesise(b_0["x"], b_0["x_lengths"], spks=b_0["spks"], generator=torch.Generator().manual_seed(3), **kw)
    o1 = m1.synthesise(
        b_1["x"], b_1["x_lengths"], spks=b_1["spks"], generator=torch.Generator().manual_seed(3),
        word_feats=b_1["word_feats"], word_idx=b_1["word_idx"], **kw,
    )  # fmt: skip
    for k in ("encoder_outputs", "decoder_outputs", "attn", "mel", "mel_lengths"):
        assert torch.equal(o0[k], o1[k]), k


# --- P2 --------------------------------------------------------------------------------------------------------
def _nonzero(p):
    return p.grad is not None and bool(p.grad.abs().sum() > 0)


def _reached_by(model, b, loss_of):
    """Names of the parameters with a nonzero gradient from ``loss_of((dur, prior, diff, attn))``, train mode."""
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    losses = model(**model_inputs(b))
    loss_of(losses).backward()
    return {n for n, p in model.named_parameters() if _nonzero(p)}


def test_p2_gradient_routing():
    m0, _ = b0()
    m1, _ = b1()
    b_0, b_1 = batch(), batch(feats=features())
    dur0 = _reached_by(m0, b_0, lambda ls: ls[0])
    dur1 = _reached_by(m1, b_1, lambda ls: ls[0])
    rest1 = _reached_by(m1, b_1, lambda ls: ls[1] + ls[2])
    assert "encoder.word_proj_dp" in dur1 and "encoder.word_proj_mu" not in dur1
    assert "encoder.word_proj_mu" in rest1 and "encoder.word_proj_dp" not in rest1
    assert dur1 == dur0 | {"encoder.word_proj_dp"}
    assert all(n.startswith("encoder.proj_w.") for n in dur0), sorted(dur0)  # the DP only, as in B0


# --- S1 / S2 ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_b1():
    model, _ = b1(*TINY_B1)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in word_params(model):
            p.copy_(0.05 * torch.randn(p.shape, generator=g))
    return model.eval()


def test_s1_padding_invariance(tiny_b1):
    feats = features()
    b = batch(feats=feats)
    mu, logw, losses = per_item_losses(tiny_b1, b)
    noisy = dict(b)
    wf, wi = b["word_feats"].clone(), b["word_idx"].clone()
    g = torch.Generator().manual_seed(12)
    for i, (w, t) in enumerate(zip(N_WORDS, T_LEN, strict=True)):
        wf[i, w + 1 :] = torch.randn(wf[i, w + 1 :].shape, generator=g).to(wf.dtype)
        wi[i, t:] = torch.randint(1, max(N_WORDS) + 1, wi[i, t:].shape, generator=g)
    noisy["word_feats"], noisy["word_idx"] = wf, wi
    mu2, logw2, losses2 = per_item_losses(tiny_b1, noisy)
    assert torch.equal(mu, mu2) and torch.equal(logw, logw2)
    assert all(torch.equal(a, c) and torch.equal(b_, d) for (a, b_), (c, d) in zip(losses, losses2, strict=True))
    for i, t in enumerate(T_LEN):
        assert not mu[i, :, t:].any() and not logw[i, :, t:].any()


def test_s2_batch_invariance(tiny_b1):
    feats = features()
    mu, logw, losses = per_item_losses(tiny_b1, batch(feats=feats))
    for i, t in enumerate(T_LEN):
        mu1, logw1, (loss1,) = per_item_losses(tiny_b1, batch(items=(i,), feats=feats))
        torch.testing.assert_close(mu[i, :, :t], mu1[0, :, :t], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(logw[i, :, :t], logw1[0, :, :t], rtol=1e-5, atol=1e-5)
        for a, c in zip(losses[i], loss1, strict=True):
            torch.testing.assert_close(a, c, rtol=1e-5, atol=1e-5)


def test_features_change_the_output(tiny_b1):
    """Control for S1/S2: with nonzero projections the features matter, so the invariances are not vacuous."""
    feats = features()
    mu, logw, _ = per_item_losses(tiny_b1, batch(feats=feats))
    mu2, logw2, _ = per_item_losses(tiny_b1, batch(feats=features(seed=1)))
    assert not torch.equal(mu, mu2) and not torch.equal(logw, logw2)


# --- data path -----------------------------------------------------------------------------------------------
def rng_states():
    return torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy()


def same_rng(a, b):
    return torch.equal(a[0], b[0]) and a[1] == b[1] and np.array_equal(a[2], b[2])


def test_collate_pads_with_a_zero_row():
    feats = features()
    wf, wi = stack_word_features(feats, max(T_LEN))
    assert wf.shape == (3, max(N_WORDS) + 1, DIM) and wf.dtype == torch.float16
    assert wi.shape == (3, max(T_LEN)) and wi.dtype == torch.int64
    assert not wf[:, 0].any()
    for i, ((f, idx), w, t) in enumerate(zip(feats, N_WORDS, T_LEN, strict=True)):
        assert torch.equal(wf[i, 1 : w + 1], f) and not wf[i, w + 1 :].any()
        assert torch.equal(wi[i, :t], idx.long()) and not wi[i, t:].any()


@pytest.fixture
def toy_manifest(tmp_path):
    """Three manifest rows with real (synthetic-noise) wavs, three speakers, B0 phoneme strings."""
    g = np.random.default_rng(0)
    rows = []
    for i, (ph, spk) in enumerate(zip(["saʊ dˈus", "ˈɨntro zˈi", "dˈəmʲl"], SPEAKERS, strict=False)):
        wav = tmp_path / f"u{i}.wav"
        sf.write(wav, (0.1 * g.standard_normal(22050 // 4 + 300 * i)).astype(np.float32), 22050)
        rows.append({"id": f"u{i}", "speaker": spk, "audio": str(wav), "text": f"t{i}", "phonemes": ph})
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path, rows


def _store_for(rows, n_words=(2, 2, 1)):
    from ro_tts_frontend import encode

    t_len = [len(encode(r["phonemes"], stress_mode="none", add_blank=True).tokens) for r in rows]
    feats = features(n_words=n_words, t_len=t_len)
    return InMemoryWordFeatureStore({r["id"]: f for r, f in zip(rows, feats, strict=True)}, dim=DIM), feats


def _dataset(path, store, n_spks=3):
    return TextMelDataset(
        path, n_spks, ["romanian_cleaners"], True, stress_mode="none",
        speaker_ids={s: i for i, s in enumerate(SPEAKERS[:n_spks])}, word_store=store,
    )  # fmt: skip


def test_get_datapoint_and_collate_with_features(toy_manifest):
    path, rows = toy_manifest
    store, feats = _store_for(rows)
    ds = _dataset(path, store)
    before = rng_states()
    points = [ds.get_datapoint(r) for r in rows]
    out = TextMelBatchCollate(3)(points)
    assert same_rng(before, rng_states()), "reading features or collating drew random numbers"
    for p, (f, idx) in zip(points, feats, strict=True):
        assert torch.equal(p["word_feats"], f) and torch.equal(p["word_idx"], idx)
        assert p["word_idx"].shape[0] == p["x"].shape[0]
    wf, wi = stack_word_features(feats, out["x"].shape[1])
    assert torch.equal(out["word_feats"], wf) and torch.equal(out["word_idx"], wi)


def test_b0_datapoints_and_batches_gain_no_key(toy_manifest):
    path, rows = toy_manifest
    ds = _dataset(path, None)
    points = [ds.get_datapoint(r) for r in rows]
    assert all("word_feats" not in p and "word_idx" not in p for p in points)
    assert "word_feats" not in TextMelBatchCollate(3)(points)


def test_stale_cache_is_refused(toy_manifest):
    path, rows = toy_manifest
    store, feats = _store_for(rows)
    short = InMemoryWordFeatureStore({rows[0]["id"]: (feats[0][0], feats[0][1][:-1])}, dim=DIM)
    with pytest.raises(ValueError, match="tokens"):
        _dataset(path, short).get_datapoint(rows[0])
    past = feats[0][1].clone()
    past[-1] = feats[0][0].shape[0] + 1
    with pytest.raises(ValueError, match="word"):
        _dataset(path, InMemoryWordFeatureStore({rows[0]["id"]: (feats[0][0], past)}, dim=DIM)).get_datapoint(rows[0])
    with pytest.raises(KeyError):
        _dataset(path, InMemoryWordFeatureStore({}, dim=DIM)).get_datapoint(rows[0])
    with pytest.raises(ValueError, match="manifest"):
        TextMelDataset(path.with_suffix(".txt"), 1, ["romanian_cleaners"], word_store=store)


def test_safetensors_shard(tmp_path):
    feats = features()
    items = {f"u{i}": f for i, f in enumerate(feats)}
    shard = tmp_path / "train.safetensors"
    write_shard(shard, items, cache_key=CACHE_KEY)
    store = SafetensorsWordFeatureStore(shard, cache_key=CACHE_KEY)
    assert store.dim == DIM
    before = rng_states()
    for uid, (f, idx) in items.items():
        got_f, got_i = store.get(uid)
        assert torch.equal(got_f, f) and torch.equal(got_i, idx)
    assert same_rng(before, rng_states())
    again = pickle.loads(pickle.dumps(store))
    assert torch.equal(again.get("u1")[0], feats[1][0])
    with pytest.raises(ValueError, match="cache_key"):
        SafetensorsWordFeatureStore(shard, cache_key="c" * 64)
    with pytest.raises(KeyError):
        store.get("missing")


# --- config ----------------------------------------------------------------------------------------------------
def test_h31_b1_is_round1_spk_plus_the_feature_blocks():
    c0 = cfg("experiment=round1_spk").model_dump(mode="json", by_alias=True)
    c1 = cfg("experiment=h31_b1", *b1_data()).model_dump(mode="json", by_alias=True)
    assert "word_features" not in c0["model"] and "word_features" not in c0["data"]
    wf_m, wf_d = c1["model"].pop("word_features"), c1["data"].pop("word_features")
    assert wf_m == {"dim": 768, "hidden": 256, "fuse": "output_add_dp", "init": "zeros_no_rng", "bias": False,
                    "dropout": 0.1}  # fmt: skip
    assert wf_d["source"] == "ro_bert_cased" and wf_d["layers"] == [9, 10, 11, 12]
    assert wf_d["revision"] == "37fb0ffb4bc4f7c4cde429626775685fb18f234f"
    assert (wf_d["do_lower_case"], wf_d["strip_accents"], wf_d["pool"], wf_d["context"]) == (
        False, False, "mean_nonpunct", "sentence",
    )  # fmt: skip
    assert (c1["arm"], c1["round"], c1["run_name"]) == ("h31_b1", "round3", "h31-b1")
    assert c1["model"] == c0["model"] and c1["data"] == c0["data"] and c1["seed"] == c0["seed"]
    differ = {"run_dir", "run_uid", "experiment", "run_name"}
    assert {k: v for k, v in c1["engine"].items() if k not in differ} == {
        k: v for k, v in c0["engine"].items() if k not in differ
    }


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["experiment=round1_spk", "model.word_features.dim=768"], "data.word_features"),
        (["experiment=h31_b1", *b1_data(), "model.word_features.dim=0"], "data.word_features"),
        (["experiment=h31_b1", *b1_data(), "model.word_features.hidden=192"], "hidden"),
        (["experiment=h31_b1", *b1_data(), "model.word_features.fuse=output_add"], "output_add_dp"),
        (["experiment=h31_b1", *b1_data(), "+model.word_features.extra=1"], "extra"),
        (["experiment=h31_b1", *b1_data(), "+data.word_features.extra=1"], "extra"),
        (["experiment=h31_b1", *b1_data(), "data.stress_mode=marks"], "marks"),
        (["experiment=h31_b1", *b1_data(), "data.word_features.revision=main"], "revision"),
        (["experiment=h31_b1", *b1_data(), "data.word_features.layers=[1,2,3,4]"], "layers"),
        (["experiment=h31_b1", *b1_data(), "data.word_features.do_lower_case=true"], "do_lower_case"),
        (["experiment=h31_b1", *b1_data(), "data.word_features.cache_key=abc"], "cache_key"),
    ],
)
def test_config_refusals(overrides, message):
    with pytest.raises(ValidationError, match=message):
        cfg(*overrides)


def test_selection_layer_spec_is_accepted():
    c = cfg("experiment=h31_b1", *b1_data(), "data.word_features.layers=[5,6,7,8]")
    assert c.data.word_features.layers == [5, 6, 7, 8]


def test_model_refuses_ignored_or_missing_features():
    m0, _ = b0(*TINY)
    m1, _ = b1(*TINY_B1)
    b = batch(feats=features())
    with pytest.raises(ValueError, match="word features"):
        m0(**model_inputs(b))
    with pytest.raises(ValueError, match="word features"):
        m1(**{k: v for k, v in model_inputs(b).items() if not k.startswith("word_")})
    bad = dict(b, word_feats=b["word_feats"][..., :100])
    with pytest.raises(ValueError, match="768"):
        m1(**model_inputs(bad))


# --- E1: export round trip --------------------------------------------------------------------------------------
N_SPK = 4


def _val_rows():
    rows = [json.loads(line) for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    return [by_spk[s][0] for s in sorted(by_spk)[:N_SPK]]


def _real_store_items(rows):
    from ro_tts_frontend import encode

    t_len = [len(encode(r["phonemes"], r["text"], stress_mode="none", add_blank=True).tokens) for r in rows]
    n_words = [len(r["text"].split()) for r in rows]
    return {r["id"]: f for r, f in zip(rows, features(n_words=n_words, t_len=t_len), strict=True)}


@pytest.fixture(scope="module")
def b1_export(tmp_path_factory):
    root = tmp_path_factory.mktemp("h31_b1")
    rows = _val_rows()
    train = root / "train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    items = _real_store_items(rows)
    shard = root / "features.safetensors"
    write_shard(shard, items, cache_key=CACHE_KEY)
    overrides = [
        "experiment=h31_b1", f"data.n_spks={N_SPK}", *b1_data(shard), "seed=3",
        f"data.train_filelist_path={train}", f"data.valid_filelist_path={train}", "data.batch_size=2",
        "data.num_workers=0", *TINY_B1, "engine.max_steps=2", "engine.log_every=1", "engine.validation_every=0",
        f"run_root={root}", "run_label=run", "engine.mixed_precision=no",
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
    return run_dir / "exports" / index["exports"][0]["file"], rows, items


@needs_manifest
def test_e1_export_round_trip(b1_export):
    from matcha.engine_config import MatchaRunConfig
    from ro_tts_infer.export import read_export

    path, _, _ = b1_export
    exp = read_export(path)
    c = MatchaRunConfig.model_validate(exp.config)
    assert c.model.word_features.dim == DIM and c.data.word_features.cache_key == CACHE_KEY
    model = MatchaAdapter(c, speakers=exp.speaker_map).build_model()
    model.load_state_dict(exp.state_dict, strict=True)
    state = model.state_dict()
    assert list(state) == list(exp.state_dict)
    assert all(torch.equal(state[k], exp.state_dict[k]) for k in state)
    assert all(exp.state_dict[k].any() for k in ("encoder.word_proj_mu", "encoder.word_proj_dp"))


@needs_manifest
def test_e1_backend_needs_a_feature_source(b1_export):
    from matcha.backend import MatchaBackend
    from ro_tts_infer.backend import item_seed
    from ro_tts_infer.contracts import SamplingSpec, SynthItem

    path, rows, items = b1_export
    with pytest.raises(ValueError, match="word features"):
        MatchaBackend().load(path, device="cpu", dtype="float32")
    other = InMemoryWordFeatureStore({k: (f[:, :100], i) for k, (f, i) in items.items()}, dim=100)
    with pytest.raises(ValueError, match="dim"):
        MatchaBackend(word_features=other).load(path, device="cpu", dtype="float32")
    b = MatchaBackend(word_features=InMemoryWordFeatureStore(items, dim=DIM))
    b.load(path, device="cpu", dtype="float32")
    row = rows[1]
    spk = b.export.speaker_row(row["speaker"])
    sampling = SamplingSpec(seed=7, nfe=4, temperature=0.667)
    (out,) = b.synthesise([SynthItem(row["id"], row["text"], speaker_id=spk)], sampling)
    tokens, stress = b.encode(row["text"])
    wf, wi = stack_word_features([items[row["id"]]], len(tokens))
    ref = b.model.synthesise(
        torch.tensor([tokens]), torch.tensor([len(tokens)]), n_timesteps=4, temperature=0.667,
        spks=torch.tensor([spk]), stress=torch.tensor([stress]), word_feats=wf, word_idx=wi,
        generator=torch.Generator().manual_seed(item_seed(7, row["id"])),
    )  # fmt: skip
    assert out.failure is None and np.array_equal(out.mel, ref["mel"][0].numpy())
    zeroed = b.model.synthesise(
        torch.tensor([tokens]), torch.tensor([len(tokens)]), n_timesteps=4, temperature=0.667,
        spks=torch.tensor([spk]), stress=torch.tensor([stress]), word_feats=torch.zeros_like(wf), word_idx=wi,
        generator=torch.Generator().manual_seed(item_seed(7, row["id"])),
    )  # fmt: skip
    assert not np.array_equal(out.mel, zeroed["mel"][0].numpy()), "the trained projections ignore the features"
