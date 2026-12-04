"""The H3.1 shard contract is shared with the offline extractor (``ro_tts_data.word_features``).

- Matcha's shard writer, reader and item check are the extractor's (one definition).
- Shards written by the extractor are read by ``safetensors.safe_open`` exactly as the pre-dedup Matcha store did
  (metadata ``format``/``cache_key``/``dim``, tensors ``<id>/word_feats`` and ``<id>/word_idx``).
- Shards written by the pre-dedup Matcha writer (``safetensors.torch.save_file``, reproduced below) are read by
  :class:`SafetensorsWordFeatureStore` unchanged.

The two interop tests need the ``safetensors`` package and are skipped without it.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcha.data import word_features as wf  # noqa: E402
from ro_tts_data import word_features as shared  # noqa: E402

KEY = "b" * 64


def items():
    g = torch.Generator().manual_seed(0)
    return {
        "u0": (torch.randn(3, 8, generator=g).to(torch.float16), torch.tensor([1, 1, 2, 2, 3], dtype=torch.int16)),
        "u1": (torch.randn(1, 8, generator=g).to(torch.float16), torch.zeros(3, dtype=torch.int16)),
    }


def test_one_definition():
    assert wf.write_shard is shared.write_shard and wf.read_shard is shared.read_shard
    assert wf.check_item is shared.check_item and wf.FORMAT == shared.FORMAT == "ro_tts.word_features/1"


def test_extractor_shards_read_by_safetensors(tmp_path):
    st = pytest.importorskip("safetensors")
    path = tmp_path / "x.safetensors"
    wf.write_shard(path, items(), cache_key=KEY, extra={"split": "val"})
    with st.safe_open(str(path), framework="pt") as f:
        assert f.metadata() == {"format": wf.FORMAT, "cache_key": KEY, "dim": "8", "split": "val"}
        assert sorted(f.keys()) == ["u0/word_feats", "u0/word_idx", "u1/word_feats", "u1/word_idx"]
        for uid, (feats, idx) in items().items():
            assert torch.equal(f.get_tensor(f"{uid}/word_feats"), feats)
            assert torch.equal(f.get_tensor(f"{uid}/word_idx"), idx)


def test_safetensors_shards_read_by_the_store(tmp_path):
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    path, data = tmp_path / "old.safetensors", items()
    tensors = {}
    for uid, (feats, idx) in sorted(data.items()):  # the pre-dedup matcha write_shard
        tensors[f"{uid}/word_feats"] = feats.contiguous()
        tensors[f"{uid}/word_idx"] = idx.contiguous()
    save_file(tensors, str(path), metadata={"format": wf.FORMAT, "cache_key": KEY, "dim": "8"})
    store = wf.SafetensorsWordFeatureStore(path, cache_key=KEY)
    assert store.dim == 8
    for uid, (feats, idx) in data.items():
        got_f, got_i = store.get(uid)
        assert torch.equal(got_f, feats) and torch.equal(got_i, idx)
