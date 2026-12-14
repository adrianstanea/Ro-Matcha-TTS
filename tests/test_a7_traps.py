"""A7 latent traps (docs/collab/contract/A7-batch-brief.md §2), gates-first: red at the pre-change commit, green after.

(b) an encoder with ``n_stress > 0`` refuses ``stress=None``; (d) ``MultiHeadAttention`` keeps no attention map;
(e) the RoPE caches are non-persistent buffers. Each fix is a no-op for every registered arm: the pinned digests were
taken at the pre-change code (contract/a6 c85a5af, laptop CPU, torch 2.6.0+cpu) and must not move.
"""
import hashlib
from types import SimpleNamespace as NS

import pytest
import torch

from matcha.models.components.text_encoder import MultiHeadAttention, RotaryPositionalEmbeddings, TextEncoder


def _encoder(n_stress):
    torch.manual_seed(0)
    enc = NS(n_feats=80, n_channels=32, filter_channels=64, n_heads=2, n_layers=2, kernel_size=3, p_dropout=0.0,
             prenet=True)
    dp = NS(filter_channels_dp=32, kernel_size=3, p_dropout=0.0)
    return TextEncoder("RoPE Encoder", enc, dp, n_vocab=20, n_stress=n_stress).eval()


def _batch():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 20, (2, 7), generator=g), torch.tensor([7, 5]), torch.randint(0, 4, (2, 7), generator=g)


def _sha(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def test_stress_encoder_refuses_missing_stress():  # (b)
    x, lengths, _ = _batch()
    with pytest.raises(ValueError, match="stress"):
        _encoder(4)(x, lengths, stress=None)


def test_no_stress_encoder_still_takes_none():  # (b)
    x, lengths, _ = _batch()
    _encoder(0)(x, lengths, stress=None)


OUT_SHA = {0: "f0ca27eb280fe757785ea5fde423c919952bd1150ad5111c9d39619ac4d873bb", 4: "de0b53b85d84041d2230b269292ddf8b4a2fd9f1e0af9aa5f30318673011abc2"}  # captured at the pre-change commit
SD_KEYS_SHA = "7cbf94e7df20cedb19f87e886727c071bf2e1f299470e291ef43fe85fbc037e8"  # sha256 of the sorted state_dict keys of _encoder(4), pre-change


@pytest.mark.parametrize("n_stress", [0, 4])
def test_encoder_outputs_unchanged(n_stress):  # (b), (d), (e)
    x, lengths, stress = _batch()
    with torch.no_grad():
        out = _encoder(n_stress)(x, lengths, stress=stress if n_stress else None)
    assert _sha(*out[:3]) == OUT_SHA[n_stress]


def test_attention_keeps_no_map():  # (d)
    x, lengths, _ = _batch()
    enc = _encoder(0)
    with torch.no_grad():
        enc(x, lengths)
    mhas = [m for m in enc.modules() if isinstance(m, MultiHeadAttention)]
    assert mhas and not any(hasattr(m, "attn") for m in mhas)


def test_rope_caches_are_non_persistent_buffers():  # (e)
    x, lengths, _ = _batch()
    enc = _encoder(4)
    with torch.no_grad():
        enc(x, lengths, stress=torch.zeros_like(x))
    ropes = [m for m in enc.modules() if isinstance(m, RotaryPositionalEmbeddings)]
    assert ropes
    for m in ropes:
        buffers = dict(m.named_buffers())
        assert "cos_cached" in buffers and "sin_cached" in buffers
    keys = sorted(enc.state_dict())
    assert not any(k.endswith(("cos_cached", "sin_cached")) for k in keys)
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == SD_KEYS_SHA
    enc.to(torch.float64)  # the CPU stand-in for .cuda(): a module move must carry the caches
    assert all(m.cos_cached.dtype == torch.float64 and m.sin_cached.dtype == torch.float64 for m in ropes)
