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
  ``dim``. The shard is refused when its cache key differs from the config's.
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

FORMAT = "ro_tts.word_features/1"
NO_WORD = 0  # ro_tts_frontend.NO_WORD


class WordFeatureStore(Protocol):
    dim: int

    def get(self, utt_id: str) -> tuple[torch.Tensor, torch.Tensor]: ...


def check_item(utt_id: str, feats: torch.Tensor, idx: torch.Tensor, dim: int, n_tokens: int | None = None) -> None:
    """Refuse a stale or malformed entry: shapes, the token count of the item and the index range."""
    if feats.ndim != 2 or feats.shape[1] != dim or not feats.is_floating_point():
        raise ValueError(f"{utt_id}: word_feats must be float (W, {dim}), got {tuple(feats.shape)} {feats.dtype}")
    if idx.ndim != 1 or idx.is_floating_point():
        raise ValueError(f"{utt_id}: word_idx must be an integer vector, got {tuple(idx.shape)} {idx.dtype}")
    if n_tokens is not None and idx.shape[0] != n_tokens:
        raise ValueError(f"{utt_id}: word_idx has {idx.shape[0]} entries for {n_tokens} tokens (stale feature cache?)")
    if idx.numel() and (int(idx.min()) < NO_WORD or int(idx.max()) > feats.shape[0]):
        raise ValueError(f"{utt_id}: word_idx outside 0..{feats.shape[0]} (the item has {feats.shape[0]} words)")


class InMemoryWordFeatureStore:
    def __init__(self, items: Mapping[str, tuple[torch.Tensor, torch.Tensor]], dim: int) -> None:
        self.items, self.dim = dict(items), dim

    def get(self, utt_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        feats, idx = self.items[utt_id]  # KeyError: an item without features
        check_item(utt_id, feats, idx, self.dim)
        return feats, idx


class SafetensorsWordFeatureStore:
    """One safetensors shard; opened lazily in each process (loader workers pickle the dataset)."""

    def __init__(self, path: str | Path, *, cache_key: str | None) -> None:
        from safetensors import safe_open  # pylint: disable=import-outside-toplevel

        self.path = Path(path)
        with safe_open(str(self.path), framework="pt") as f:
            meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{self.path}: format {meta.get('format')!r}, expected {FORMAT!r}")
        if cache_key is not None and meta.get("cache_key") != cache_key:
            raise ValueError(f"{self.path}: cache_key {meta.get('cache_key')!r} != the config's {cache_key!r}")
        self.cache_key, self.dim = meta.get("cache_key"), int(meta["dim"])
        self._file, self._names = None, frozenset()

    def __getstate__(self) -> dict:
        return self.__dict__ | {"_file": None, "_names": frozenset()}

    def get(self, utt_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self._file is None:
            from safetensors import safe_open  # pylint: disable=import-outside-toplevel

            self._file = safe_open(str(self.path), framework="pt")
            self._names = frozenset(self._file.keys())
        names = (f"{utt_id}/word_feats", f"{utt_id}/word_idx")
        if names[0] not in self._names:
            raise KeyError(f"{utt_id}: no word features in {self.path}")
        feats, idx = (self._file.get_tensor(n) for n in names)
        check_item(utt_id, feats, idx, self.dim)
        return feats, idx


def write_shard(
    path: str | Path, items: Mapping[str, tuple[torch.Tensor, torch.Tensor]], *, cache_key: str, extra=None
) -> None:
    """Write ``items`` (utt_id -> (word_feats, word_idx)) as one shard in :data:`FORMAT` (the extractor's output)."""
    from safetensors.torch import save_file  # pylint: disable=import-outside-toplevel

    dims = {f.shape[1] for f, _ in items.values()}
    if len(dims) != 1:
        raise ValueError(f"one feature dim per shard, got {sorted(dims)}")
    (dim,) = dims
    tensors = {}
    for uid, (feats, idx) in sorted(items.items()):
        check_item(uid, feats, idx, dim)
        tensors[f"{uid}/word_feats"] = feats.contiguous()
        tensors[f"{uid}/word_idx"] = idx.contiguous()
    meta = {str(k): str(v) for k, v in (extra or {}).items()}
    save_file(tensors, str(path), metadata=meta | {"format": FORMAT, "cache_key": cache_key, "dim": str(dim)})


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
