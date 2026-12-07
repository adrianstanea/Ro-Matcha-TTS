"""SPK arms (research/35 §7; docs/collab/contract/SPK-brief.md §3.3-§3.6): the frozen speaker-embedding cache, x_ref
sampling, and the speaker-table rows.

numpy + torch only (no SpeechBrain, no ``ro_tts_eval``): the encoder E runs offline in the eval image and this module
reads what it wrote.

**The cache** (brief §3.3): one ``EmbeddingSet`` per split, as ``ro_tts_eval.speaker.EmbeddingSet.save`` writes it
(``<split>.emb.npz`` with ``ids``, ``audio_sha256`` (of the source file's bytes), ``speakers`` and the raw (N, 192)
fp32 ``emb``; ``<split>.emb.npz.judge.json``, EVAL's record), plus ``MANIFEST.json``, whose sha256 is
``data.spk_emb.sha256``. The MANIFEST keys read here: ``splits = {<split>: {file, sha256, record, manifest_sha256}}``
(the npz's sha256, the judge record and the source JSONL's sha256); any other top-level key is carried, not read.
:meth:`SpkEmbStore.load` checks the MANIFEST's sha256, every split's npz sha256, that its judge.json equals the
MANIFEST's record, that the record is the pinned encoder's (``ENCODERS``), the shapes, and that every embedding is
finite and non-zero; npz files are read with ``allow_pickle=False``. It L2-normalises once, in fp32
(``e / max(‖e‖₂, 1e-12)``, ``torch.nn.functional.normalize``): ê. :meth:`SpkEmbStore.check_rows` checks the rows a run
uses against its manifest (speaker and the audio sha256).

**x_ref** (§3.4): for item i at position p of its speaker's pool (the sorted train ids of that speaker, n ids),
``k = int.from_bytes(sha256(f"ro-tts/spk/xref/{seed}/{step}/{item_id}")[:8], "big") % (n - 1)`` and x_ref =
``pool[k + (k >= p)]``: never the item, every other utterance of the speaker equally likely, and no random generator
is touched.

**Rows** (§3.6): ``speaker_mean`` = normalize(mean of ê over the ids, summed in sorted-id order, sequentially in fp32).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

EMB_DIM = 192
XREF_SALT = "ro-tts/spk/xref"
# model.spk_enc.encoder -> what every judge record of its cache must carry (brief §4)
ENCODERS = {
    "sb_ecapa": {
        "model_id": "speechbrain/spkrec-ecapa-voxceleb",
        "revision": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
    },
    "campplus_zh": {"file_sha256": "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"},
}
NPZ_KEYS = ("ids", "audio_sha256", "speakers", "emb")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids) -> str:
    """The K-isolation record of a row's utterances (brief §3.6): sha256 of the JSON list of the sorted ids."""
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def xref_digest(ids) -> float:
    """``spk/xref_digest``: the low 52 bits of sha256 over the step's x_ref ids (JSON, in batch order), exact as a
    float64."""
    digest = hashlib.sha256(json.dumps(list(ids)).encode()).digest()
    return float(int.from_bytes(digest, "big") & ((1 << 52) - 1))


def xref_k(seed: int, step: int, item_id: str, n: int) -> int:
    """The stateless draw k in [0, n - 1) for an item whose speaker's pool has n ids (n >= 2)."""
    digest = hashlib.sha256(f"{XREF_SALT}/{seed}/{step}/{item_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (n - 1)


def speaker_mean(vectors: torch.Tensor) -> torch.Tensor:
    """normalize(mean of the rows), the rows in the caller's (sorted-id) order: a sequential fp32 sum, divided by n."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError(f"need a non-empty (n, dim) stack of embeddings, got shape {tuple(vectors.shape)}")
    acc = torch.zeros(vectors.shape[1], dtype=torch.float32)
    for v in vectors.float():
        acc = acc + v
    return torch.nn.functional.normalize(acc / vectors.shape[0], dim=0)


class SpkEmbStore:
    """The checked, normalised embedding cache: ê by utterance id (fp32, CPU)."""

    def __init__(self, manifest_sha256: str, encoder: str, revision: str, index: dict, unit: torch.Tensor, splits):
        self.manifest_sha256, self.encoder, self.revision = manifest_sha256, encoder, revision
        self._index = index  # id -> (row in unit, speaker, audio sha256)
        self._unit = unit
        self.splits = splits  # split -> (its source manifest's sha256, its ids)

    @classmethod
    def load(cls, manifest: str, sha256: str, encoder: str) -> "SpkEmbStore":
        if encoder not in ENCODERS:
            raise ValueError(f"unknown speaker encoder {encoder!r}; known: {sorted(ENCODERS)}")
        path = Path(manifest)
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != sha256:
            raise ValueError(f"{path}: MANIFEST sha256 {actual} != data.spk_emb.sha256 {sha256}")
        splits = json.loads(raw).get("splits")
        if not isinstance(splits, dict) or not splits:
            raise ValueError(f"{path}: no splits")
        index: dict = {}
        units, split_ids = [], {}
        for name, entry in sorted(splits.items()):
            ids, hashes, speakers, unit = _load_split(path.parent, name, entry, encoder)
            split_ids[name] = (entry["manifest_sha256"], frozenset(ids))
            base = sum(u.shape[0] for u in units)
            units.append(unit)
            for k, (uid, h, s) in enumerate(zip(ids, hashes, speakers, strict=True)):
                if uid in index:
                    raise ValueError(f"{path}: utterance {uid!r} is in more than one split")
                index[uid] = (base + k, s, h)
        want = ENCODERS[encoder]
        revision = want.get("revision") or want["file_sha256"]
        return cls(actual, encoder, revision, index, torch.cat(units), split_ids)

    def vectors(self, ids) -> torch.Tensor:
        """ê of the given utterances, stacked in the given order: (len(ids), 192) fp32."""
        missing = [i for i in ids if i not in self._index]
        if missing:
            raise KeyError(f"{len(missing)} utterance(s) not in the speaker-embedding cache, e.g. {missing[:3]}")
        return self._unit[[self._index[i][0] for i in ids]]

    def check_rows(self, rows) -> None:
        """Every manifest row (``id``, ``speaker``, ``sha256``) is in the cache with the same speaker and audio
        sha256."""
        for r in rows:
            uid = r["id"]
            if uid not in self._index:
                raise KeyError(f"utterance {uid!r} is not in the speaker-embedding cache")
            _, speaker, audio = self._index[uid]
            if speaker != r["speaker"]:
                raise ValueError(f"{uid}: cache speaker {speaker!r} != manifest speaker {r['speaker']!r}")
            if r.get("sha256") is None:
                raise ValueError(f"{uid}: the manifest row has no audio sha256 to check the cache against")
            if audio != r["sha256"]:
                raise ValueError(f"{uid}: cache audio sha256 {audio} != manifest sha256 {r['sha256']}")


def _load_split(root: Path, name: str, entry: dict, encoder: str):
    """One split's EmbeddingSet, checked against its MANIFEST entry; returns (ids, hashes, speakers, ê)."""
    npz = root / entry["file"]
    if _sha256_file(npz) != entry["sha256"]:
        raise ValueError(f"{npz}: npz sha256 differs from MANIFEST.json's for split {name!r}")
    record = json.loads(Path(f"{npz}.judge.json").read_text(encoding="utf-8"))
    if record != entry["record"]:
        raise ValueError(f"{npz}: its judge record differs from MANIFEST.json's for split {name!r}")
    for key, value in ENCODERS[encoder].items():
        if record.get(key) != value:
            raise ValueError(f"split {name!r}: record {key} {record.get(key)!r} is not {encoder}'s pinned {value!r}")
    with np.load(npz, allow_pickle=False) as z:
        if set(z.files) != set(NPZ_KEYS):
            raise ValueError(f"{npz}: keys {sorted(z.files)}, expected {sorted(NPZ_KEYS)}")
        ids, hashes, speakers = (tuple(z[k].tolist()) for k in NPZ_KEYS[:3])
        emb = z["emb"]
    n = len(ids)
    if emb.dtype != np.float32 or emb.shape != (n, EMB_DIM):
        raise ValueError(f"{npz}: emb {emb.dtype} {emb.shape}, expected float32 ({n}, {EMB_DIM})")
    if len(set(ids)) != n or len(hashes) != n or len(speakers) != n:
        raise ValueError(f"{npz}: ids, hashes and speakers must align, with unique ids")
    if not np.isfinite(emb).all():
        raise ValueError(f"{npz}: non-finite embedding")
    if (np.linalg.norm(emb, axis=1) == 0).any():
        raise ValueError(f"{npz}: zero embedding (no direction to normalise)")
    unit = torch.nn.functional.normalize(torch.from_numpy(emb.copy()), dim=1)
    return ids, hashes, speakers, unit


class XRefSampler:
    """x_ref per item (brief §3.4). ``pools``: speaker row -> that speaker's train ids, sorted."""

    def __init__(self, pools: dict):
        small = [s for s, pool in pools.items() if len(pool) < 2]
        if small:
            raise ValueError(f"speaker row(s) {small}: x_ref needs at least 2 train utterances per speaker")
        self.pools = {s: tuple(pool) for s, pool in pools.items()}
        self._where = {uid: (s, p) for s, pool in self.pools.items() for p, uid in enumerate(pool)}

    @classmethod
    def from_rows(cls, rows, index: dict) -> "XRefSampler":
        """From the train manifest rows and the speaker map's ``index`` (speaker code -> row)."""
        pools: dict = {}
        for r in rows:
            pools.setdefault(index[r["speaker"]], []).append(r["id"])
        return cls({s: tuple(sorted(v)) for s, v in pools.items()})

    def draw(self, seed: int, step: int, ids, spks) -> list[str]:
        """The x_ref id of every item; ``spks`` are the items' speaker rows (checked against the pools)."""
        out = []
        for uid, s in zip(ids, spks, strict=True):
            where = self._where.get(uid)
            if where is None or where[0] != s:
                raise ValueError(f"item {uid!r} (speaker row {s}) is not in that speaker's x_ref pool")
            pool, p = self.pools[s], where[1]
            k = xref_k(seed, step, uid, len(pool))
            out.append(pool[k + (k >= p)])
        return out


@dataclass(frozen=True)
class SpkRun:
    """What a training run of an SPK arm needs besides the model (built by ``matcha.train_engine.speaker_encoder``).

    Base run: ``table`` (the per-speaker rows, (n_spks, 192)) and ``sampler``. Adaptation: ``adapt_row`` (ē_K).
    ``meta`` is the export metadata ``spk_ref`` (brief §3.6)."""

    store: SpkEmbStore
    meta: dict
    table: torch.Tensor | None = None
    sampler: XRefSampler | None = None
    adapt_row: torch.Tensor | None = None


def prepare(store: SpkEmbStore, rows, speakers, *, train_sha256: str | None = None, base_meta: dict | None = None):
    """The run's SPK set-up from its training manifest ``rows`` and its ``SpeakerMap``.

    A base run (``base_meta`` None) needs ``train_sha256`` (its train manifest's): the cache must hold exactly that
    manifest's ids, every row's audio sha256 checked; the table rows are the speakers' renormalised train means. An
    adaptation (``base_meta`` = the base's ``spk_ref``, same cache) reads only its K-set rows: ē_K."""
    rows = list(rows)
    store.check_rows(rows)
    by_spk: dict = {}
    for r in rows:
        by_spk.setdefault(r["speaker"], []).append(r["id"])
    meta = {"encoder": store.encoder, "revision": store.revision, "cache_manifest_sha256": store.manifest_sha256}
    if base_meta is None:
        if train_sha256 is None:
            raise ValueError("a base run needs its train manifest's sha256")
        if set(by_spk) != set(speakers.speakers):
            raise ValueError("the train manifest's speakers are not the speaker map's")
        cached = [ids for sha, ids in store.splits.values() if sha == train_sha256]
        if cached != [frozenset(r["id"] for r in rows)]:
            raise ValueError(
                "the speaker-embedding cache has no split built from this train manifest (by its sha256) with exactly "
                "its ids: the x_ref pools would not be the train set"
            )
        index = speakers.index
        sampler = XRefSampler.from_rows(rows, index)
        table = torch.stack([speaker_mean(store.vectors(sorted(by_spk[s]))) for s in speakers.speakers])
        rows_meta = {s: {"n": len(by_spk[s]), "ids_sha256": ids_sha256(by_spk[s])} for s in speakers.speakers}
        return SpkRun(store, meta | {"rows": rows_meta}, table=table, sampler=sampler)
    for key in ("encoder", "revision", "cache_manifest_sha256"):
        if base_meta.get(key) != meta[key]:
            raise ValueError(
                f"the init_from base's spk_ref {key} {base_meta.get(key)!r} != this run's {meta[key]!r} "
                "(data.spk_emb.sha256 / model.spk_enc.encoder must be the base's)"
            )
    (speaker,) = by_spk  # train_engine.speaker_map refuses an adaptation set of more than one speaker
    if speaker != speakers.adapt_speaker:
        raise ValueError(f"the adaptation rows are speaker {speaker!r}, the map's adaptation speaker is another")
    ids = sorted(by_spk[speaker])
    rows_meta = dict(base_meta["rows"]) | {speaker: {"n": len(ids), "ids_sha256": ids_sha256(ids)}}
    return SpkRun(store, meta | {"rows": rows_meta}, adapt_row=speaker_mean(store.vectors(ids)))


def spk_meta_of(state: dict) -> dict | None:
    """The ``spk_ref`` a checkpoint records: top level in exports, the adapter state in engine checkpoints."""
    return state.get("spk_ref") or (state.get("adapter") or {}).get("spk_ref")
