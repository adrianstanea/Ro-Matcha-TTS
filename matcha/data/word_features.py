"""Contextual word features for H3.1 arm B1 (research/32 §1.4 and §8, research/26 A7): the feature store.

The features are computed offline (frozen Romanian BERT, pooled to the whitespace words of ``ro_canon(text)``,
z-scored with train-split statistics, fp16) together with each item's word index per token
(``ro_tts_frontend.word_index``). Training and synthesis only read them, by utterance id, through a
:class:`WordFeatureStore`:

- ``get(utt_id) -> (word_feats, word_idx)``: ``word_feats`` is (W, dim) float, one row per word; ``word_idx`` is
  (T_text,) integer, one entry per encoded token (after ``add_blank``): 1..W, or 0 (:data:`NO_WORD`) for "no word";
  a flagged item maps every token to 0, so its features are zeroed (research/26 A7(c)).
- :class:`SafetensorsWordFeatureStore` reads one shard per split. Tensors ``<utt_id>/word_feats`` and
  ``<utt_id>/word_idx``; metadata ``format`` = :data:`FORMAT`, ``cache_key`` (sha256, research/32 §1.4 step 5),
  ``dim``. The shard is refused when its cache key differs from the config's. The format, :func:`check_item`,
  :func:`write_shard` and :func:`read_shard` are defined once, in ``ro_tts_data.word_features`` (the offline
  extractor), and re-exported here; that module reads and writes the safetensors container itself, so neither
  side needs the ``safetensors`` package.
- :class:`InMemoryWordFeatureStore` holds the same pairs in a dict (tests, precomputed inference features).

Nothing here draws random numbers. :func:`stack_word_features` builds the batch tensors: ``word_feats``
(B, W_max + 1, dim) whose row 0 is the all-zero "no word" row and whose rows past an item's words are zero,
and ``word_idx`` (B, T_max) int64 padded with 0, so padding gathers the zero row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import torch

from ro_tts_data.word_features import (  # one definition of the shard contract: the extractor's
    FORMAT,
    NO_WORD,
    ShardReader,
    check_item,
    read_shard,
    write_shard,
)

__all__ = [
    "FORMAT",
    "NO_WORD",
    "InMemoryWordFeatureStore",
    "SafetensorsWordFeatureStore",
    "WordFeatureStore",
    "check_item",
    "read_shard",
    "stack_word_features",
    "write_shard",
]


class WordFeatureStore(Protocol):
    dim: int

    def get(self, utt_id: str) -> tuple[torch.Tensor, torch.Tensor]: ...


class InMemoryWordFeatureStore:
    def __init__(self, items: Mapping[str, tuple[torch.Tensor, torch.Tensor]], dim: int) -> None:
        self.items, self.dim = dict(items), dim

    def get(self, utt_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        feats, idx = self.items[utt_id]  # KeyError: an item without features
        check_item(utt_id, feats, idx, self.dim)
        return feats, idx


class SafetensorsWordFeatureStore:
    """One shard, read through ``ro_tts_data.word_features.ShardReader`` (header validated on open, the cache key
    checked unless ``cache_key`` is None; items read lazily). Picklable: the reader holds no open file, so each
    loader worker reads on its own."""

    def __init__(self, path: str | Path, *, cache_key: str | None) -> None:
        self.path = Path(path)
        self._reader = ShardReader(self.path, expect_cache_key=cache_key)
        self.cache_key, self.dim = self._reader.cache_key, self._reader.dim

    def get(self, utt_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        feats, idx = self._reader.get(utt_id)  # KeyError: an item without features
        return torch.from_numpy(feats), torch.from_numpy(idx)


def stack_word_features(
    items: Sequence[tuple[torch.Tensor, torch.Tensor]], t_max: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch tensors ``(word_feats (B, W_max + 1, dim), word_idx (B, t_max) int64)``; row 0 and all padding are 0."""
    w_max = max(f.shape[0] for f, _ in items)
    dim, dtype = items[0][0].shape[1], items[0][0].dtype
    word_feats = torch.zeros((len(items), w_max + 1, dim), dtype=dtype)
    word_idx = torch.zeros((len(items), t_max), dtype=torch.long)
    for i, (feats, idx) in enumerate(items):
        word_feats[i, 1 : feats.shape[0] + 1] = feats
        word_idx[i, : idx.shape[0]] = idx
    return word_feats, word_idx
