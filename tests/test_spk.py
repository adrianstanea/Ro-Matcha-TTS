"""SPK, the frozen speaker-encoder arms (research/35 §7; docs/collab/contract/SPK-brief.md, signed by THESIS on
collab/contract 2df01eb, research/35 §7.1 at collab/thesis 7a4344d).

Pre-registered fork-side CPU gates. The criteria are the brief's §6, written here before the SPK code existed; the
pinned values were computed as stated next to them. ``round3_spk_enc`` (arm B) = R1-spk with ``spks = P(ê)``,
``P = Linear(192 -> 64)`` and ê the L2-normalised frozen-encoder embedding of another train utterance of the same
speaker (x_ref); ``round3_spk_fused`` (arm C) = B plus ``R[id]``, a zero-initialised (n_spks, 64) residual table;
``round3_spk_enc_cam`` = B with the CAM++ fallback encoder (config only here).

Test data: everything is synthetic and built under ``tmp_path`` at test time (tones written as 22.05 kHz wavs, made-up
phoneme strings, random 192-d "embeddings"); no corpus audio, text, embedding cache or checkpoint is read. The cache
fixture has the brief's §3.3 layout: one ``EmbeddingSet`` per split (``<split>.emb.npz`` with ``ids``,
``audio_sha256``, ``speakers`` and the raw (N, 192) fp32 ``emb``, plus ``<split>.emb.npz.judge.json``, as
``ro_tts_eval.speaker.EmbeddingSet.save`` writes them) and a ``MANIFEST.json`` whose sha256 is ``data.spk_emb.sha256``.
The MANIFEST is the umbrella writer's (``scripts/spk/extract_spk_emb.py`` on ``contract/spk-engine`` c3c2665, format
``ro_tts.spk_emb/1``): top-level ``format``, ``encoder`` (``model.spk_enc.encoder``), ``revision`` and ``splits``, each
split ``{file, sha256 (of the npz), judge_file, judge_sha256, judge (the judge record), n, speakers, source_manifest,
source_manifest_sha256}``; its other keys are carried, not interpreted. ``ids_sha256`` is ``spk_cache.ids_sha256``'s
rule (sha256 of the sorted ids joined by a newline).

Gates (brief §6; tolerances: bitwise unless stated):

- **D0, flag off = the base commit.** For round1, round1_marks, round1_spk, round2_s2, round2_s5 and h31_b1 the probe
  of ``tests/_spk_probe.py`` (state_dict, the global RNG after the build, a fixed-seed train-mode forward with all
  three losses and every gradient, a fixed-``item_seed`` CPU synthesis) equals, as sha256, what the same probe gave
  at the base Ro-Matcha-TTS ``fa95827`` (``D0_BASE``). No existing config carries ``spk_enc`` or ``spk_emb``, and the
  existing arms' resolved configs, identities and models have no SPK key.
- **D0b.** B and C at the same seed: every pre-existing ``state_dict`` entry (``spk_emb`` included; names, order,
  dtypes, bytes) and the global CPU RNG right after the build (every CUDA device too, where present; the CUDA half
  is a P0 item) are bitwise R1-spk's; the new entries are exactly ``spk_ref_table``, ``spk_proj.{weight,bias}`` (+
  ``spk_res`` under C); B's and C's ``spk_proj`` are bitwise equal and equal ``nn.Linear(192, 64)`` built after
  ``torch.manual_seed(spk_init_seed(seed))``; ``spk_res`` is all zero; the table rows are the renormalised per-speaker
  means of the train embeddings (§3.6), summed in sorted-id order.
- **C≡B.** At init, with the same batch and x_ref, C's three losses and every gradient of a shared parameter equal B's
  bitwise.
- **D0c.** One adapter ``training_step`` of B and of R1-spk from the same state, batch and step, after the engine's
  per-step reseed: the global RNG state after ``training_step`` (and after ``backward``) is equal.
- **X (x_ref).** (i) The same (seed, step, item) gives the same x_ref in two processes. (ii) On 10⁵ draws x_ref ≠ the
  item, x_ref is in the item's speaker's train pool, and every other pool member is drawn. (iii) Selection leaves the
  global torch (CPU and CUDA), Python and NumPy RNG states unchanged (the DataLoader workers only carry ids; selection
  runs in the main process). (iv) Informational: per-speaker use counts over one epoch, χ² printed. The draw is the
  brief's formula, pinned independently here.
- **A0-A3 (CPU part).** B and C through the engine: two uninterrupted 8-step runs match bit for bit in every logged
  value (``spk/xref_digest``, ``spk/norm`` and C's ``spk/res_norm`` included) and in the final training state; runs
  stopped after step 3 (mid-epoch) and step 6 (epoch boundary, right after a validation) and resumed match control A.
  Under ``MATCHA_TEST_DEVICE=cuda`` (the V100 P-gate, tests/test_spk_pgate.py) the same runs train with fp16 AMP +
  GradScaler and also check one GPU per run segment and the final GradScaler state (the CPU checks are unchanged).
- **K-isolation (fork side).** (a) The adaptation export's row 4 of ``spk_ref_table`` equals ``normalize(mean ê)``
  recomputed from the cache over exactly the ``adapt_bas_10`` ids, bitwise, and its ``spk_ref.rows.bas.ids_sha256`` is
  that list's. (b) With an access-logging store and dataset, a 2-step adaptation run plus its export read no
  embedding of the adaptation speaker outside the K-set, and audio only of the K-set and of the base speakers' val
  items. (d) The x_ref pools are exactly the train manifest's ids per speaker: no val or adaptation id can be drawn.
  (c) fork side: the model the K = 0 export is built from (``matcha.train_engine.k0_parts``, the pieces the
  umbrella's ``scripts/spk_k0_export.py`` takes, through its check_init / set_seed / build_model / init_weights path)
  equals the ``bas_10`` adaptation engine's model before its first optimiser step, bitwise, and its set-up keeps only
  the K-set's embeddings. The script itself and the EVAL reference-id half of (d) are the umbrella's.
- **Routing.** B: ``spk_emb`` gets no gradient, ``spk_proj`` gets a non-zero one from the prior and from the flow
  loss, ``dur_loss`` alone reaches no speaker parameter. C: the ``spk_res`` rows of the batch's speakers get non-zero
  gradients, the others zero.
- **Engine path.** round3_spk_enc and round3_spk_fused: 2 tiny CPU steps through ``matcha.train_engine``, export,
  ``check_backend``, synthesis by speaker code; ``spk_emb`` did not move; adaptation from that base (``bas_10``, 2
  steps), export, ``check_backend``, synthesis by the adaptation speaker's code. (The K = 0 export is the umbrella's.)
- **Config, store, numerics.** The SPK arms are round1_spk plus the two blocks; the §3.5/§4 refusals; the identity
  carries ``spk_emb_sha256`` instead of ``data.spk_emb``; the store's checks (manifest, npz and record hashes, encoder
  revision, per-row audio sha256, no pickles, 192-d, finite and non-zero); the speaker branch is fp32 under autocast.

The engine's ``TrainAdapter.begin_step(step)`` hook (brief §3.2, F5) is the umbrella's (``contract/spk-engine``).
Where the installed ``ro_tts_train`` predates it, :func:`install_engine_hook` emulates exactly that interface: a no-op
``TrainAdapter.begin_step`` and ``Engine._train_step`` calling ``adapter.begin_step(self.step)`` first (the reseed and
``training_step`` follow inside it; the hook only stores the step, so its place relative to the reseed is immaterial).

    python tests/test_spk.py train <hydra overrides>   # matcha.train_engine with the hook (emulated if absent)
    python tests/test_spk.py xref <train.jsonl>        # the X(i) digest (the second process)
"""

import copy
import hashlib
import inspect
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _spk_probe import probe  # noqa: E402
from matcha import adapter as adapter_mod  # noqa: E402
from matcha.adapter import MatchaAdapter, dp_stress_seed, spk_init_seed  # noqa: E402
from matcha.spk_ref import (  # noqa: E402
    SpkEmbStore,
    XRefSampler,
    ids_sha256,
    speaker_mean,
    xref_digest,
    xref_k,
)

DEVICE = os.environ.get("MATCHA_TEST_DEVICE", "cpu")
assert DEVICE in ("cpu", "cuda"), DEVICE

# --- D0 ------------------------------------------------------------------------------------------------------------
# tests/_spk_probe.py (sha256 275a76b1...ffa67d3) run at the base Ro-Matcha-TTS fa95827 (git archive + that file),
# umbrella archive 478d796 packages, bogdan/ro-tts-matcha:latest (sha256:ee1707dac48a) on staria, CPU, GPUs masked
# (cuda False), 2026-12-07 (log /home/staria/bogdan/verify/spk1-logs/d0-base-probe.log, sha256 fb526f5e...f05070;
# the same JSON as the first run before the probe's imports were ruff-sorted, d0-base-probe-pre-ruff.log).
# state, rng and step0 equal tests/test_m1.py's D0_BASE (the same probe with another synthesis item id).
D0_BASE = {
    "round1": {
        "state": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "rng": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "step0": "0e7081ab30c78103aa6761b06fc21aaf3df2634b2cd0630b07f97e6c28aae7cd",
        "synth": "38e90924797a0f1f8e8594f0dc5a50e88e61475ff146c419d4c68b27fb7a944a",
    },
    "round1_marks": {
        "state": "4de043b6cb9d0aaa05ac152414d4fe021972fa9e63cf63addb2c76ffc943fdc5",
        "rng": "144d8467e5c0e72679f6704349bbd7ea96be493ed31fe22785658875d7915f87",
        "step0": "0e7081ab30c78103aa6761b06fc21aaf3df2634b2cd0630b07f97e6c28aae7cd",
        "synth": "38e90924797a0f1f8e8594f0dc5a50e88e61475ff146c419d4c68b27fb7a944a",
    },
    "round1_spk": {
        "state": "521ef5c3aa5937aa2b9e75f54cc64cb53840977275d0895362bf87565efedcd8",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "748601362c3001bcc05aa888ce77b57ff1a8583d62a995f8637180530db82a4c",
        "synth": "ba904e89d046ead6e51eeae187165a9eee7f3b0cc08bd9903003c5b683324aa9",
    },
    "round2_s2": {
        "state": "d1d0078be191f54c8a90d586eba68f15ab6254fe08454da4c4163fd274e3c56e",
        "rng": "7dcf43b1eb33a5accb63a40733c0434e0579cdee4551931518cbbaaa0af5fa87",
        "step0": "946193bdc73e830e471df7b40e0472b4ddc63282cd70927ebc7914619d3fd1fe",
        "synth": "ff2b7981c023964f32ecd89d571bc4794cd5fb53eaaaca251eb8ca28f598b9e6",
    },
    "round2_s5": {
        "state": "2033f82abfe5d737ee426cee5d92d1519ebbde21de0d90443d132c15de94383d",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "d8745ad8d2fb9d01beada52750b2a0bd8b56f788fb57e7a4ad6fb7a621de4ad2",
        "synth": "ba904e89d046ead6e51eeae187165a9eee7f3b0cc08bd9903003c5b683324aa9",
    },
    "h31_b1": {
        "state": "d4a8ccc54657e6fb1299df301c12e9012f96fecdcc24c926e569f8c3fcbdb0b5",
        "rng": "ddb2d38fc5a2dd526951f053d9bc0200f8d785fa84739e9ba199a9c680a08fc3",
        "step0": "569b00b1fbe89d160787f9f223713879bedd39fb47bab3bb34a784dad0df9d02",
        "synth": "ba904e89d046ead6e51eeae187165a9eee7f3b0cc08bd9903003c5b683324aa9",
    },
}

# D1's seed helper (Ro-Matcha-TTS bc21aa3, matcha/adapter.py), kept textually identical so the D1 x SPK merge is a
# no-op hunk (CONTRACT's instruction for this branch).
DERIVED_SEED_BC21AA3 = '''def _derived_seed(salt: str, seed: int) -> int:
    """The first 8 bytes of sha256("<salt>/<seed>"), big-endian, as a 63-bit integer."""
    digest = hashlib.sha256(f"{salt}/{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1
'''

# --- the arms and the synthetic corpus -----------------------------------------------------------------------------
SPK = {"round3_spk_enc": ("enc", "sb_ecapa"), "round3_spk_fused": ("fused", "sb_ecapa")}
CAM = "round3_spk_enc_cam"
ECAPA = {"model_id": "speechbrain/spkrec-ecapa-voxceleb", "revision": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"}
CAMPP_SHA256 = "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"
BASE = ("s00", "s01", "s02", "s03")  # base speakers (synthetic codes)
ADAPT = "bas"  # the adaptation speaker's code (synthetic data)
N_TRAIN, N_ADAPT_POOL, K_SET = 3, 6, (1, 3, 4)  # train utterances per speaker; the "950" split; the K-set positions
SEED = 3
TINY = (
    "model.encoder.encoder_params.n_channels=32", "model.encoder.encoder_params.filter_channels=64",
    "model.encoder.encoder_params.filter_channels_dp=32", "model.encoder.encoder_params.n_layers=1",
    "model.decoder.channels=[32,32]", "model.decoder.attention_head_dim=16", "model.decoder.num_mid_blocks=1",
)  # fmt: skip
PHONES = "abdefiklmnoprstuvz"
STEPS, STOPS, VAL_EVERY = 8, (3, 6), 6  # 12 train rows, batch 2: 6 batches per epoch
VOLATILE = ("time", "elapsed")
TRAINING_STATE = ("model", "optimizer", "schedulers", "scaler", "step", "sampler", "adapter", "rng")
NEW_KEYS = {"enc": {"spk_ref_table", "spk_proj.weight", "spk_proj.bias"}}
NEW_KEYS["fused"] = NEW_KEYS["enc"] | {"spk_res"}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _tone(rng, n: int) -> np.ndarray:
    t = np.arange(n) / 22050.0
    f1, f2 = rng.uniform(110, 260), rng.uniform(600, 2400)
    x = 0.3 * np.sin(2 * np.pi * f1 * t) + 0.1 * np.sin(2 * np.pi * f2 * t) + 0.02 * rng.standard_normal(n)
    return x.astype(np.float32)


def _phonemes(rng) -> str:
    words = ["".join(rng.choice(list(PHONES), size=int(rng.integers(2, 4)))) for _ in range(int(rng.integers(2, 4)))]
    return " ".join(words) + "."


def ecapa_record() -> dict:
    """An EVAL judge record (``ro_tts_eval.judges.speaker_encoders.embed``'s keys) for the pinned ECAPA revision."""
    return {
        "encoder": "ecapa", **ECAPA, "device": "cpu", "resampler_id": "soxr-0.5.0.post1-VHQ-16000",
        "versions": {"torch": "test", "transformers": None, "speechbrain": "1.1.2", "numpy": "test"},
        "code_commit": "test", "image_id": "test",
    }  # fmt: skip


def save_embedding_set(path: Path, ids, hashes, speakers, emb: np.ndarray, record: dict) -> None:
    """As ``ro_tts_eval.speaker.EmbeddingSet.save``: an npz of ids, audio_sha256, speakers and raw fp32 emb, plus the
    judge record next to it."""
    np.savez(path, ids=np.array(ids), audio_sha256=np.array(hashes), speakers=np.array(speakers), emb=emb)
    Path(f"{path}.judge.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def write_cache(
    cache: Path, splits: dict, manifests: dict, embs: dict, record: dict | None = None, encoder: str = "sb_ecapa"
) -> Path:
    """The §3.3 cache in the umbrella writer's format: per split an EmbeddingSet (rows sorted by id, as ``embed`` sorts
    them) and MANIFEST.json."""
    cache.mkdir(parents=True, exist_ok=True)
    record = record or ecapa_record()
    entries = {}
    for name, rows in splits.items():
        order = sorted(range(len(rows)), key=lambda i: rows[i]["id"])
        npz = cache / f"{name}.emb.npz"
        save_embedding_set(
            npz,
            [rows[i]["id"] for i in order],
            [rows[i]["sha256"] for i in order],
            [rows[i]["speaker"] for i in order],
            embs[name][order].astype(np.float32),
            record,
        )
        judge = Path(f"{npz}.judge.json")
        entries[name] = {
            "file": npz.name,
            "sha256": _sha_bytes(npz.read_bytes()),
            "judge_file": judge.name,
            "judge_sha256": _sha_bytes(judge.read_bytes()),
            "judge": record,
            "n": len(rows),
            "speakers": dict(sorted(Counter(r["speaker"] for r in rows).items())),
            "source_manifest": str(manifests[name]),
            "source_manifest_sha256": _sha_bytes(Path(manifests[name]).read_bytes()),
        }
    revision = ECAPA["revision"] if encoder == "sb_ecapa" else CAMPP_SHA256
    manifest = {
        "format": "ro_tts.spk_emb/1", "encoder": encoder, "revision": revision, "threads": 1, "speechbrain": "1.1.2",
        "hyperparams_sha256": "6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41",
        "image_id": "sha256:test", "code_commit": "test", "emb_dim": 192, "stored": "raw", "splits": entries,
        "subsets": {},
    }  # fmt: skip
    path = cache / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_corpus(root: Path, seed: int = 0) -> SimpleNamespace:
    """Synthetic manifests (``ro_tts_data.contracts.ManifestRow`` rows), wavs and the embedding cache."""
    rng = np.random.default_rng(seed)
    wav = root / "wav"
    wav.mkdir(parents=True)
    plan = {
        "train": [(s, i) for s in BASE for i in range(N_TRAIN)],
        "val": [(s, 0) for s in BASE],
        "adapt_bas_950": [(ADAPT, i) for i in range(N_ADAPT_POOL)],
    }
    rows = {}
    for split, items in plan.items():
        rows[split] = []
        for spk, i in items:
            uid = f"{spk}-{split.split('_')[0]}-{i:03d}"
            path = wav / f"{uid}.wav"
            n = int(rng.integers(15000, 21000))
            import soundfile as sf  # pylint: disable=import-outside-toplevel

            sf.write(path, _tone(rng, n), 22050, subtype="PCM_16")
            rows[split].append(
                {
                    "id": uid, "speaker": spk, "audio": str(path), "audio_source": "original", "text": "synthetic",
                    "text_seen_in_train": False, "sha256": _sha_bytes(path.read_bytes()), "sample_rate": 22050,
                    "duration": n / 22050, "phonemes": _phonemes(rng),
                }
            )  # fmt: skip
    rows["adapt_bas_10"] = [rows["adapt_bas_950"][i] for i in K_SET]
    files = {name: _write_jsonl(root / f"{name}.jsonl", r) for name, r in rows.items()}
    centres = {s: rng.standard_normal(192) for s in (*BASE, ADAPT)}
    embs = {
        name: np.stack([centres[r["speaker"]] * 4 + rng.standard_normal(192) for r in rows[name]]).astype(np.float32)
        for name in plan
    }
    manifest = write_cache(root / "cache", {k: rows[k] for k in plan}, files, embs)
    return SimpleNamespace(
        root=root, rows=rows, files=files, manifest=manifest, sha256=_sha_bytes(manifest.read_bytes())
    )


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return write_corpus(tmp_path_factory.mktemp("spk_corpus"))


def spk_overrides(arm: str, c: SimpleNamespace, *, train=None, valid=None, seed: int = SEED) -> list[str]:
    out = [
        f"experiment={arm}", f"seed={seed}", f"data.n_spks={len(BASE)}",
        f"data.train_filelist_path={train or c.files['train']}", f"data.valid_filelist_path={valid or c.files['val']}",
    ]  # fmt: skip
    if arm in SPK or arm == CAM:
        out += [f"data.spk_emb.cache={c.manifest}", f"data.spk_emb.sha256={c.sha256}"]
    return out


def compose(*overrides: str):
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from matcha.train_engine import load_config

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(hydra_compose("train_engine.yaml", overrides=list(overrides)))


def setup_arm(arm: str, c: SimpleNamespace, *extra: str, seed: int = SEED):
    """(config, adapter) as matcha.train_engine builds them for a base run: the speaker map, the SPK set-up."""
    from matcha.train_engine import speaker_encoder, speaker_map

    cfg = compose(*spk_overrides(arm, c, seed=seed), *extra)
    speakers = speaker_map(cfg)
    spk = speaker_encoder(cfg, speakers) if cfg.model.spk_enc is not None else None
    return cfg, MatchaAdapter(cfg, speakers=speakers, spk=spk)


def build(arm: str, c: SimpleNamespace, *extra: str, seed: int = SEED):
    """(config, adapter, model, global CPU RNG and CUDA RNGs right after the build): set_seed, then build_model."""
    from accelerate.utils import set_seed

    cfg, adapter = setup_arm(arm, c, *extra, seed=seed)
    set_seed(cfg.seed)
    model = adapter.build_model()
    cuda = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    return cfg, adapter, model, torch.get_rng_state(), cuda


def fixed_batch(c: SimpleNamespace, spks=(0, 2, 3), seed: int = 7) -> dict:
    """A fixed ragged batch of 3 (padded as the collate pads) with train ids of the given speakers."""
    g = torch.Generator().manual_seed(seed)
    x_lengths, y_lengths = torch.tensor([11, 7, 9]), torch.tensor([40, 24, 33])
    x = torch.randint(1, 178, (3, 11), generator=g)
    y = 2.0 * torch.randn(3, 80, 40, generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
        y[i, :, y_lengths[i] :] = 0.0
    ids = [next(r["id"] for r in c.rows["train"] if r["speaker"] == BASE[s]) for s in spks]
    return {
        "x": x, "x_lengths": x_lengths, "y": y, "y_lengths": y_lengths, "spks": torch.tensor(spks), "durations": None,
        "stress": None, "ids": ids, "filepaths": ["-"] * 3, "x_texts": ["-"] * 3,
    }  # fmt: skip


def fixed_ref(seed: int = 11) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(3, 192, generator=g), dim=1)


def _forward(model, b: dict, spk_ref=None):
    keys = ("x", "x_lengths", "y", "y_lengths", "spks")
    return model(**{k: b[k] for k in keys}, spk_ref=spk_ref)[:3]


def install_engine_hook() -> bool:
    """Emulate the umbrella's ``TrainAdapter.begin_step`` hook (brief §3.2) when the installed engine lacks it; returns
    whether it emulated. The emulation: a no-op default on ``TrainAdapter`` and ``Engine._train_step`` calling
    ``self.adapter.begin_step(self.step)`` before the original (which reseeds, then calls ``training_step``)."""
    from ro_tts_train import TrainAdapter
    from ro_tts_train import engine as engine_mod

    if "begin_step" in vars(TrainAdapter):
        return False
    TrainAdapter.begin_step = lambda self, step: None
    original = engine_mod.Engine._train_step

    def _train_step(self, batch):
        self.adapter.begin_step(self.step)
        return original(self, batch)

    engine_mod.Engine._train_step = _train_step
    return True


@pytest.fixture
def engine_hook(monkeypatch):
    from ro_tts_train import TrainAdapter
    from ro_tts_train import engine as engine_mod

    if "begin_step" in vars(TrainAdapter):
        return
    original = engine_mod.Engine._train_step

    def _train_step(self, batch):
        self.adapter.begin_step(self.step)
        return original(self, batch)

    monkeypatch.setattr(TrainAdapter, "begin_step", lambda self, step: None, raising=False)
    monkeypatch.setattr(engine_mod.Engine, "_train_step", _train_step)


# === D0 ============================================================================================================


@pytest.mark.parametrize("arm", list(D0_BASE))
def test_d0_flag_off_is_the_base_commit(arm):
    assert probe(arm) == D0_BASE[arm]


def test_d0_no_existing_config_carries_spk_keys():
    existing = [p for p in (ROOT / "configs").rglob("*.yaml") if not p.stem.startswith("round3_spk")]
    assert len(existing) > 20
    for p in existing:
        text = p.read_text(encoding="utf-8")
        assert "spk_enc" not in text and "spk_emb:" not in text, p


@pytest.mark.parametrize("arm", list(D0_BASE))
def test_d0_existing_arms_have_no_spk_key(arm):
    from _spk_probe import build as probe_build

    c, model, _ = probe_build(arm)
    dump = c.model_dump(mode="json", by_alias=True)
    assert "spk_enc" not in dump["model"] and "spk_emb" not in dump["data"]
    assert c.model.spk_enc is None and c.data.spk_emb is None
    assert "spk_emb_sha256" not in c.identity_config()
    assert not {k for k in model.state_dict() if k.startswith(("spk_ref_table", "spk_proj", "spk_res"))}
    assert getattr(model, "spk_mode", None) is None


# === D0b ===========================================================================================================


@pytest.mark.parametrize("arm", list(SPK))
def test_d0b_preexisting_state_and_rng_are_r1spks(corpus, arm):
    _, _, r1, rng_r1, cuda_r1 = build("round1_spk", corpus)
    _, _, m, rng_m, cuda_m = build(arm, corpus)
    base, new = r1.state_dict(), m.state_dict()
    assert set(new) - set(base) == NEW_KEYS[SPK[arm][0]]
    assert [k for k in new if k in base] == list(base)  # names and order
    for k, v in base.items():
        assert new[k].dtype == v.dtype and torch.equal(new[k], v), k
    assert torch.equal(rng_m, rng_r1)
    assert len(cuda_m) == len(cuda_r1) and all(torch.equal(a, b) for a, b in zip(cuda_m, cuda_r1, strict=True))


@pytest.mark.parametrize("arm", list(SPK))
def test_d0b_build_seeds_cuda_exactly_as_r1spk(corpus, arm, monkeypatch):
    """D0b's CUDA half, checkable without a GPU: building an SPK arm makes the same CUDA seeding calls as
    building R1-spk (torch.manual_seed queues a lazy CUDA reseed that fork_rng(devices=[]) does not undo).
    Mutation: ``torch.manual_seed`` in place of ``torch.default_generator.manual_seed`` in the SPK block."""
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: calls.append(("all", int(s))))
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda s: calls.append(("one", int(s))))
    build("round1_spk", corpus)
    r1_calls, calls[:] = list(calls), []
    build(arm, corpus)
    assert calls == r1_calls


def test_d0b_b_and_c_share_the_projection_and_c_residual_is_zero(corpus):
    _, _, b, _, _ = build("round3_spk_enc", corpus)
    _, _, c, _, _ = build("round3_spk_fused", corpus)
    _, _, b2, _, _ = build("round3_spk_enc", corpus, seed=SEED + 1)
    for k in ("spk_proj.weight", "spk_proj.bias"):
        assert torch.equal(b.state_dict()[k], c.state_dict()[k]), k
        assert not torch.equal(b.state_dict()[k], b2.state_dict()[k]), k  # the init follows the run seed
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spk_init_seed(SEED))
        ref = torch.nn.Linear(192, 64)
    assert torch.equal(b.spk_proj.weight, ref.weight) and torch.equal(b.spk_proj.bias, ref.bias)
    assert c.spk_res.shape == (len(BASE), 64) and not c.spk_res.any() and c.spk_res.requires_grad
    assert getattr(b, "spk_res", None) is None
    assert b.spk_mode == "enc" and c.spk_mode == "fused"
    assert "spk_ref_table" in dict(b.named_buffers()) and "spk_ref_table" not in dict(b.named_parameters())


def test_spk_init_seed_and_the_shared_derivation():
    expected = int.from_bytes(hashlib.sha256(b"ro-tts/spk/proj/1").digest()[:8], "big") >> 1
    assert spk_init_seed(1) == expected and 0 <= expected < 2**63
    assert len({spk_init_seed(s) for s in (1, 2, 3)}) == 3 and spk_init_seed(1) != dp_stress_seed(1)
    assert inspect.getsource(adapter_mod._derived_seed) == DERIVED_SEED_BC21AA3
    assert dp_stress_seed(1) == int.from_bytes(hashlib.sha256(b"ro-tts/s5/dp_stress/1").digest()[:8], "big") >> 1


def _manual_mean(vectors: torch.Tensor) -> torch.Tensor:
    """normalize(mean): a sequential fp32 sum in the given (sorted-id) order, divided by n, then L2-normalised."""
    acc = torch.zeros(vectors.shape[1], dtype=torch.float32)
    for v in vectors:
        acc = acc + v
    return torch.nn.functional.normalize(acc / vectors.shape[0], dim=0)


def _cache_vectors(c: SimpleNamespace, split: str, ids) -> torch.Tensor:
    """ê recomputed from the cache files themselves: raw fp32 rows of the split, L2-normalised (``F.normalize``)."""
    z = np.load(c.manifest.parent / f"{split}.emb.npz", allow_pickle=False)
    unit = torch.nn.functional.normalize(torch.from_numpy(z["emb"]).float(), dim=1)
    where = {i: k for k, i in enumerate(z["ids"].tolist())}
    return torch.stack([unit[where[i]] for i in ids])


@pytest.mark.parametrize("arm", list(SPK))
def test_d0b_table_rows_are_renormalised_train_means(corpus, arm):
    _, _, m, _, _ = build(arm, corpus)
    for s, code in enumerate(BASE):
        ids = sorted(r["id"] for r in corpus.rows["train"] if r["speaker"] == code)
        want = _manual_mean(_cache_vectors(corpus, "train", ids))
        assert torch.equal(m.spk_ref_table[s], want), code
    assert m.spk_ref_table.dtype == torch.float32 and m.spk_ref_table.shape == (len(BASE), 192)


def test_ids_sha256_is_spk_caches_rule():
    # scripts/spk/spk_cache.py (contract/spk-engine c3c2665): sha256 of the sorted ids joined by "\n", UTF-8
    assert ids_sha256(["b-2", "a-1", "c-3"]) == hashlib.sha256(b"a-1\nb-2\nc-3").hexdigest()


def test_speaker_mean_is_the_sorted_sequential_rule():
    g = torch.Generator().manual_seed(3)
    v = torch.nn.functional.normalize(torch.randn(37, 192, generator=g), dim=1)
    assert torch.equal(speaker_mean(v), _manual_mean(v))


# === C≡B ===========================================================================================================


def test_c_equals_b_at_init(corpus):
    _, _, b, _, _ = build("round3_spk_enc", corpus, *TINY)
    _, _, c, _, _ = build("round3_spk_fused", corpus, *TINY)
    batch, ref = fixed_batch(corpus), fixed_ref()
    out = {}
    for name, m in (("b", b), ("c", c)):
        m.train()
        torch.manual_seed(5)
        losses = _forward(m, batch, ref)
        sum(losses).backward()
        out[name] = (losses, torch.get_rng_state(), {n: p.grad for n, p in m.named_parameters()})
    for lb, lc in zip(out["b"][0], out["c"][0], strict=True):
        assert torch.equal(lb, lc)
    assert torch.equal(out["b"][1], out["c"][1])
    shared = out["b"][2]
    assert set(out["c"][2]) - set(shared) == {"spk_res"}
    for n, g in shared.items():
        gc = out["c"][2][n]
        assert (g is None) == (gc is None), n
        assert g is None or torch.equal(g, gc), n


# === D0c ===========================================================================================================


@pytest.mark.parametrize("arm", list(SPK))
def test_d0c_global_rng_draws_per_step_are_r1spks(corpus, arm, engine_hook):
    from ro_tts_train.engine import _reseed

    states = {}
    for name in ("round1_spk", arm):
        _, ad, m, _, _ = build(name, corpus, *TINY)
        m.train()
        ad.begin_step(7)
        _reseed(SEED, 7)
        loss, _ = ad.training_step(m, fixed_batch(corpus))
        after_step = torch.get_rng_state()
        loss.backward()
        states[name] = (after_step, torch.get_rng_state())
    assert torch.equal(states[arm][0], states["round1_spk"][0])
    assert torch.equal(states[arm][1], states["round1_spk"][1])


# === X (x_ref) =====================================================================================================


def _formula_k(seed: int, step: int, item: str, n: int) -> int:
    digest = hashlib.sha256(f"ro-tts/spk/xref/{seed}/{step}/{item}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (n - 1)


def _pools(rows, index) -> dict:
    pools: dict = {}
    for r in rows:
        pools.setdefault(index[r["speaker"]], []).append(r["id"])
    return {s: tuple(sorted(v)) for s, v in pools.items()}


def xref_record(train: Path) -> str:
    """The X(i) record: every train item's x_ref at seeds 1-2 and steps 0, 1, 7, 499,999, as a sha256."""
    rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines() if line.strip()]
    index = {s: i for i, s in enumerate(sorted({r["speaker"] for r in rows}))}
    sampler = XRefSampler.from_rows(rows, index)
    ids = [r["id"] for r in rows]
    spks = [index[r["speaker"]] for r in rows]
    out = [sampler.draw(seed, step, ids, spks) for seed in (1, 2) for step in (0, 1, 7, 499_999)]
    return _sha_bytes(json.dumps(out).encode())


def test_x_i_same_inputs_same_xref_in_two_processes(corpus):
    here = xref_record(corpus.files["train"])
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    res = subprocess.run(
        [sys.executable, str(Path(__file__)), "xref", str(corpus.files["train"])],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=True,
    )  # fmt: skip
    assert res.stdout.strip().splitlines()[-1] == here
    rows = corpus.rows["train"]
    index = {s: i for i, s in enumerate(BASE)}
    sampler = XRefSampler.from_rows(rows, index)
    ids, spks = [r["id"] for r in rows], [index[r["speaker"]] for r in rows]
    assert sampler.draw(1, 0, ids, spks) == sampler.draw(1, 0, ids, spks)
    draws = {tuple(sampler.draw(1, step, ids, spks)) for step in range(20)}
    assert len(draws) > 1  # the step enters the draw


def test_x_formula_is_the_briefs():
    pool = tuple(f"u{k:03d}" for k in range(9))
    sampler = XRefSampler({0: pool})
    for step in range(50):
        for p, item in enumerate(pool):
            k = _formula_k(1, step, item, len(pool))
            assert xref_k(1, step, item, len(pool)) == k
            assert sampler.draw(1, step, [item], [0]) == [pool[k + (k >= p)]]


def test_x_ii_excludes_the_item_and_stays_in_its_speakers_train_pool():
    sizes = {0: 2, 1: 3, 2: 7, 3: 50, 4: 400}
    pools = {s: tuple(f"spk{s}-{k:04d}" for k in range(n)) for s, n in sizes.items()}
    sampler = XRefSampler(pools)
    items = [(s, i) for s, pool in pools.items() for i in pool]
    seen = {s: Counter() for s in pools}
    n_draws, step = 0, 0
    while n_draws < 100_000:
        batch = items[(step * 64) % len(items) :][:64] or items[:64]
        got = sampler.draw(2, step, [i for _, i in batch], [s for s, _ in batch])
        for (s, item), ref in zip(batch, got, strict=True):
            assert ref != item and ref in pools[s]
            seen[s][ref] += 1
        n_draws += len(batch)
        step += 1
    for s, pool in pools.items():
        assert set(seen[s]) == set(pool), s  # every member is drawn (each is the "other" of some item)


def test_x_iii_selection_leaves_every_rng_unchanged(corpus, engine_hook):
    _, ad, _, _, _ = build("round3_spk_enc", corpus, *TINY)
    torch.manual_seed(123)
    random.seed(5)
    np.random.seed(6)
    before = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    cuda = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    ad.begin_step(11)
    out = ad.add_spk_ref(fixed_batch(corpus))
    assert out["spk_ref"].shape == (3, 192) and out["spk_ref"].dtype == torch.float32
    assert torch.equal(before[0], torch.get_rng_state())
    assert before[1] == random.getstate() and np.array_equal(before[2], np.random.get_state()[1])
    assert all(torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all() if cuda else [], strict=True))


def test_x_adapter_draws_at_the_engines_step(corpus):
    """The adapter's x_ref is the formula's at the step ``begin_step`` gave: the same items get other refs at other
    steps (a draw keyed on a fixed or stale step fails here), and their ê are the store's."""
    _, ad, _, _, _ = build("round3_spk_enc", corpus, *TINY)
    batch = fixed_batch(corpus)
    pools = _pools(corpus.rows["train"], {s: i for i, s in enumerate(BASE)})
    seen = set()
    for step in (0, 1, 2, 7, 1000):
        ad.begin_step(step)
        out = ad.add_spk_ref(batch)
        want = []
        for uid, s in zip(batch["ids"], batch["spks"].tolist(), strict=True):
            pool = pools[s]
            p, k = pool.index(uid), _formula_k(SEED, step, uid, len(pool))
            want.append(pool[k + (k >= p)])
        assert out["spk_ref_ids"] == want, step
        assert torch.equal(out["spk_ref"], ad.spk.store.vectors(want))
        seen.add(tuple(want))
    assert len(seen) > 1


def test_x_adapter_draws_follow_the_engines_data_seed(corpus):
    """x_ref is training-time randomness, which the engine's split seeds put under ``engine.data_seed`` with the data
    order (M0-M1 engine brief (f)): set, the draw is the formula's at that seed; unset (every registered run), at the
    run seed. Added after the d1-m1-spk merge's code review. Mutation: the draw keyed on ``cfg.seed``."""
    data_seed = SEED + 8
    _, split, _, _, _ = build("round3_spk_enc", corpus, *TINY, f"+engine.data_seed={data_seed}")
    _, plain, _, _, _ = build("round3_spk_enc", corpus, *TINY)
    assert split.cfg.seed == plain.cfg.seed == SEED and split.cfg.engine.data_seed == data_seed
    batch = fixed_batch(corpus)
    pools = _pools(corpus.rows["train"], {s: i for i, s in enumerate(BASE)})

    def want(seed: int, step: int) -> list[str]:
        out = []
        for uid, s in zip(batch["ids"], batch["spks"].tolist(), strict=True):
            pool = pools[s]
            p, k = pool.index(uid), _formula_k(seed, step, uid, len(pool))
            out.append(pool[k + (k >= p)])
        return out

    differ = 0
    for step in (0, 1, 2, 7, 1000):
        split.begin_step(step)
        plain.begin_step(step)
        assert split.add_spk_ref(batch)["spk_ref_ids"] == want(data_seed, step), step
        assert plain.add_spk_ref(batch)["spk_ref_ids"] == want(SEED, step), step
        differ += want(data_seed, step) != want(SEED, step)
    assert differ > 0  # the two seeds give other refs somewhere, so the fixture separates them


def test_x_iv_use_counts_over_one_epoch_informational(capsys):
    pools = {s: tuple(f"spk{s}-{k:03d}" for k in range(60)) for s in range(4)}
    sampler = XRefSampler(pools)
    items = [(s, i) for s, pool in pools.items() for i in pool]
    order = random.Random(0).sample(items, len(items))
    counts = {s: Counter() for s in pools}
    for step in range(0, len(order), 16):
        batch = order[step : step + 16]
        for (s, _), ref in zip(batch, sampler.draw(1, step // 16, [i for _, i in batch], [s for s, _ in batch]),
                               strict=True):  # fmt: skip
            counts[s][ref] += 1
    for s, pool in pools.items():
        n = sum(counts[s].values())
        expected = n / len(pool)
        chi2 = sum((counts[s][u] - expected) ** 2 / expected for u in pool)
        print(f"X(iv) speaker {s}: {n} draws over {len(pool)} utterances, chi2 = {chi2:.2f} (df {len(pool) - 1})")
        assert n == len(pool)


def test_xref_digest_is_the_low_52_bits_of_sha256():
    ids = ["b", "a", "c"]
    want = int.from_bytes(hashlib.sha256(json.dumps(ids).encode()).digest(), "big") & ((1 << 52) - 1)
    assert xref_digest(ids) == float(want) and int(xref_digest(ids)) == want
    assert xref_digest(ids) != xref_digest(sorted(ids))


# === Routing =======================================================================================================


def _grads(model) -> dict:
    return {n: p.grad for n, p in model.named_parameters()}


def _zero(g) -> bool:
    return g is None or not g.any()


@pytest.mark.parametrize("arm", list(SPK))
def test_routing(corpus, arm):
    _, _, m, _, _ = build(arm, corpus, *TINY)
    m.train()
    batch, ref = fixed_batch(corpus, spks=(0, 2, 2)), fixed_ref()
    torch.manual_seed(5)
    dur, prior, diff = _forward(m, batch, ref)
    (dur + prior + diff).backward()
    g = _grads(m)
    assert _zero(g["spk_emb.weight"])
    assert g["spk_proj.weight"].abs().sum() > 0 and g["spk_proj.bias"].abs().sum() > 0
    assert "spk_ref_table" not in g
    if SPK[arm][0] == "fused":
        rows = g["spk_res"].abs().sum(1)
        assert rows[0] > 0 and rows[2] > 0 and rows[1] == 0 and rows[3] == 0
    for which in ("dur", "prior", "diff"):
        m.zero_grad(set_to_none=True)
        torch.manual_seed(5)
        losses = dict(zip(("dur", "prior", "diff"), _forward(m, batch, ref), strict=True))
        losses[which].backward()
        g = _grads(m)
        speaker = [n for n in g if n.startswith(("spk_emb", "spk_proj", "spk_res"))]
        if which == "dur":
            assert all(_zero(g[n]) for n in speaker), which
        else:
            assert g["spk_proj.weight"].abs().sum() > 0, which
            assert _zero(g["spk_emb.weight"]), which


# === Numerics: the speaker branch is fp32 under autocast ==========================================================


@pytest.mark.parametrize("arm", list(SPK))
def test_speaker_branch_is_fp32_under_autocast(corpus, arm):
    _, _, m, _, _ = build(arm, corpus, *TINY)
    spks, ref = torch.tensor([0, 2, 3]), fixed_ref()
    plain = m._speaker_vector(spks, ref)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        auto = m._speaker_vector(spks, ref)
        table = m._speaker_vector(spks, None)
    assert auto.dtype == torch.float32 and torch.equal(plain, auto)
    assert table.dtype == torch.float32 and torch.equal(table, m._speaker_vector(spks, None))
    with torch.no_grad():
        want = m.spk_proj(m.spk_ref_table[spks])
        if SPK[arm][0] == "fused":
            want = want + m.spk_res[spks]
    assert torch.equal(table, want)  # no x_ref: the speaker's table row (validation, synthesis)
    with torch.no_grad():
        want_ref = m.spk_proj(ref)
        if SPK[arm][0] == "fused":
            want_ref = want_ref + m.spk_res[spks]
    assert torch.equal(plain, want_ref) and not torch.equal(plain, table)  # with x_ref: P(ê of x_ref), not the row


def test_spk_ref_is_refused_without_the_speaker_encoder(corpus):
    _, _, m, _, _ = build("round1_spk", corpus, *TINY)
    with pytest.raises(ValueError, match="spk_ref"):
        _forward(m, fixed_batch(corpus), fixed_ref())


@pytest.mark.parametrize("arm", list(SPK))
def test_training_step_conditions_on_the_drawn_x_ref(corpus, arm):
    """The adapter's loss is the model's with ``spk_ref`` = ê of the step's x_ref draws (the batch reaches the model
    through ``get_losses``), not the table-row loss."""
    _, ad, m, _, _ = build(arm, corpus, *TINY)
    m.train()
    batch = fixed_batch(corpus)
    ad.begin_step(5)
    torch.manual_seed(9)
    loss, logs = ad.training_step(m, batch)
    ref = ad.add_spk_ref(batch)["spk_ref"]
    torch.manual_seed(9)
    want = sum(_forward(m, batch, ref))
    torch.manual_seed(9)
    table = sum(_forward(m, batch, None))
    assert torch.equal(loss, want) and not torch.equal(loss, table)
    assert logs["spk/xref_digest"] == xref_digest(ad.add_spk_ref(batch)["spk_ref_ids"])


def test_training_step_needs_the_spk_set_up(corpus):
    cfg, ad = setup_arm("round3_spk_enc", corpus)
    bare = MatchaAdapter(cfg, speakers=ad.speakers)  # no table, no x_ref: training would condition on P(0)
    with pytest.raises(RuntimeError, match="spk="):
        bare.training_step(ad.build_model(), fixed_batch(corpus))


def test_training_step_needs_begin_step(corpus):
    _, ad, m, _, _ = build("round3_spk_enc", corpus, *TINY)
    with pytest.raises(RuntimeError, match="begin_step"):
        ad.training_step(m, fixed_batch(corpus))


# === The store (brief §3.3) ========================================================================================


def test_store_loads_normalises_and_checks_rows(corpus):
    store = SpkEmbStore.load(str(corpus.manifest), corpus.sha256, "sb_ecapa")
    ids = sorted(r["id"] for r in corpus.rows["train"])[:5]
    assert torch.equal(store.vectors(ids), _cache_vectors(corpus, "train", ids))
    assert store.manifest_sha256 == corpus.sha256 and store.revision == ECAPA["revision"]
    store.check_rows(corpus.rows["train"])
    store.check_rows(corpus.rows["adapt_bas_10"])
    bad = copy.deepcopy(corpus.rows["train"])
    bad[2]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="audio sha256"):
        store.check_rows(bad)
    with pytest.raises(ValueError, match="speaker"):
        store.check_rows([corpus.rows["train"][0] | {"speaker": "s03"}])
    with pytest.raises(ValueError, match="sha256"):
        store.check_rows([corpus.rows["train"][0] | {"sha256": None}])
    with pytest.raises(KeyError, match="nope"):
        store.vectors(["nope"])


@pytest.mark.parametrize("which", ["none", "two"])
def test_prepare_refuses_an_adaptation_set_without_exactly_one_speaker(corpus, which):
    """``prepare`` names the problem for an empty or a two-speaker adaptation set (it was a bare unpacking error).
    Added after the d1-m1-spk merge's code review."""
    from matcha.spk_ref import prepare

    from ro_tts_data.speakers import SpeakerMap

    store = SpkEmbStore.load(str(corpus.manifest), corpus.sha256, "sb_ecapa")
    meta = {"encoder": store.encoder, "revision": store.revision, "cache_manifest_sha256": store.manifest_sha256}
    speakers = SpeakerMap.build(BASE, n_spks=len(BASE), adapt_speaker=ADAPT)
    rows = [] if which == "none" else [corpus.rows["adapt_bas_10"][0], corpus.rows["train"][0]]
    with pytest.raises(ValueError, match="exactly one speaker"):
        prepare(store, rows, speakers, base_meta=meta | {"rows": {}})


def test_store_with_only_ids_keeps_only_those(corpus):
    k_ids = sorted(r["id"] for r in corpus.rows["adapt_bas_10"])
    store = SpkEmbStore.load(str(corpus.manifest), corpus.sha256, "sb_ecapa", only_ids=k_ids)
    assert store.ids == frozenset(k_ids) and set(store.splits) == {"adapt_bas_950"}
    assert torch.equal(store.vectors(k_ids), _cache_vectors(corpus, "adapt_bas_950", k_ids))
    others = sorted({r["id"] for r in corpus.rows["adapt_bas_950"]} - set(k_ids))
    with pytest.raises(KeyError):
        store.vectors(others[:1])
    with pytest.raises(KeyError, match="nope"):
        SpkEmbStore.load(str(corpus.manifest), corpus.sha256, "sb_ecapa", only_ids=[*k_ids, "nope"])


def _variant(
    tmp_path: Path, c: SimpleNamespace, *, emb=None, record=None, tweak=None, encoder="sb_ecapa"
) -> tuple[Path, str]:
    """A copy of the corpus cache with one change; returns (MANIFEST path, its sha256)."""
    splits = {k: c.rows[k] for k in ("train", "val", "adapt_bas_950")}
    embs = {}
    for k in splits:
        z = np.load(c.manifest.parent / f"{k}.emb.npz", allow_pickle=False)
        where = {i: n for n, i in enumerate(z["ids"].tolist())}
        embs[k] = np.stack([z["emb"][where[r["id"]]] for r in splits[k]])
    if emb is not None:
        embs = emb(embs)
    path = write_cache(tmp_path / "cache", splits, c.files, embs, record, encoder)
    if tweak is not None:
        tweak(path.parent)
    return path, _sha_bytes(path.read_bytes())


def _rewrite_manifest(cache: Path, edit) -> None:
    m = json.loads((cache / "MANIFEST.json").read_text())
    edit(m)
    (cache / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("manifest_sha256", "MANIFEST"),
        ("npz_changed", "npz"),
        ("record_differs", "record"),
        ("manifest_judge_differs", "differs from MANIFEST"),
        ("judge_bytes_differ", "judge"),
        ("judge_file_elsewhere", "not train.emb.npz's judge record"),
        ("format", "format"),
        ("manifest_encoder", "encoder/revision"),
        ("manifest_revision", "encoder/revision"),
        ("wrong_revision", "revision"),
        ("campplus_wanted", "revision|file_sha256|campplus"),
        ("dim_256", "192"),
        ("zero_row", "zero"),
        ("nan_row", "finite"),
        ("pickled_ids", "pickle|object"),
        ("missing_split_file", "train"),
    ],
)
def test_store_refusals(corpus, tmp_path, case, match):
    encoder = "sb_ecapa"
    kw: dict = {}
    if case == "wrong_revision":
        kw["record"] = ecapa_record() | {"revision": "1" * 40}
    elif case == "dim_256":
        kw["emb"] = lambda e: {k: np.concatenate([v, v[:, :64]], axis=1) for k, v in e.items()}
    elif case == "zero_row":
        kw["emb"] = lambda e: e | {"train": np.concatenate([np.zeros_like(e["train"][:1]), e["train"][1:]])}
    elif case == "nan_row":
        kw["emb"] = lambda e: e | {"train": np.concatenate([np.full_like(e["train"][:1], np.nan), e["train"][1:]])}
    elif case == "npz_changed":
        kw["tweak"] = lambda d: (d / "train.emb.npz").write_bytes((d / "train.emb.npz").read_bytes() + b"\0")
    elif case == "record_differs":
        kw["tweak"] = lambda d: Path(f"{d / 'train.emb.npz'}.judge.json").write_text(
            json.dumps(ecapa_record() | {"device": "cuda"})
        )
    elif case == "manifest_judge_differs":  # judge.json untouched (its sha256 holds), the MANIFEST's copy edited
        kw["tweak"] = lambda d: _rewrite_manifest(d, lambda m: m["splits"]["train"]["judge"].update(device="cuda"))
    elif case == "judge_bytes_differ":  # the same record, re-serialised: not the bytes the MANIFEST hashed
        kw["tweak"] = lambda d: Path(f"{d / 'train.emb.npz'}.judge.json").write_text(json.dumps(ecapa_record()))
    elif case == "judge_file_elsewhere":  # REVIEW collab/review fe92669: the MANIFEST names another split's judge file,
        # byte-identical (one record for every split), so only the path clause of the judge check can refuse it
        def elsewhere(d):
            other = d / "val.emb.npz.judge.json"
            assert other.read_bytes() == Path(f"{d / 'train.emb.npz'}.judge.json").read_bytes()
            _rewrite_manifest(d, lambda m: m["splits"]["train"].update(judge_file=other.name))

        kw["tweak"] = elsewhere
    elif case == "format":
        kw["tweak"] = lambda d: _rewrite_manifest(d, lambda m: m.update(format="ro_tts.spk_emb/0"))
    elif case == "manifest_encoder":
        kw["tweak"] = lambda d: _rewrite_manifest(d, lambda m: m.update(encoder="campplus_zh"))
    elif case == "manifest_revision":
        kw["tweak"] = lambda d: _rewrite_manifest(d, lambda m: m.update(revision="1" * 40))
    elif case == "pickled_ids":

        def pickled(d):
            z = dict(np.load(d / "train.emb.npz", allow_pickle=False))
            np.savez(d / "train.emb.npz", **(z | {"ids": np.array(z["ids"].tolist(), dtype=object)}))
            sha = _sha_bytes((d / "train.emb.npz").read_bytes())
            _rewrite_manifest(d, lambda m: m["splits"]["train"].update(sha256=sha))

        kw["tweak"] = pickled
    elif case == "missing_split_file":
        kw["tweak"] = lambda d: (d / "train.emb.npz").unlink()
    elif case == "campplus_wanted":
        encoder = "campplus_zh"
    path, sha = _variant(tmp_path, corpus, **kw)
    if case == "manifest_sha256":
        sha = "f" * 64
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        SpkEmbStore.load(str(path), sha, encoder)


def test_store_accepts_a_campplus_cache_for_the_fallback(corpus, tmp_path):
    record = {"encoder": "campplus_zh", "file_sha256": CAMPP_SHA256, "resampler_id": "soxr-0.5.0.post1-VHQ-16000"}
    path, sha = _variant(tmp_path, corpus, record=record, encoder="campplus_zh")
    store = SpkEmbStore.load(str(path), sha, "campplus_zh")
    assert store.revision == CAMPP_SHA256
    with pytest.raises(ValueError):
        SpkEmbStore.load(str(path), sha, "sb_ecapa")


# === Config (brief §4) =============================================================================================

CACHE = ["data.spk_emb.cache=/store/cache/spk_emb/x/MANIFEST.json", "data.spk_emb.sha256=" + "c" * 64]
LABELS = "data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"
WORD_DATA = (
    "+data.word_features={source: ro_bert_cased, revision: 37fb0ffb4bc4f7c4cde429626775685fb18f234f, "
    "do_lower_case: false, strip_accents: false, layers: [9, 10, 11, 12], pool: mean_nonpunct, context: sentence, "
    f"zscore_stats: '{'a' * 64}', cache_key: '{'b' * 64}', train_shard: '/tmp/none.safetensors', "
    "valid_shard: '/tmp/none.safetensors'}"
)
SPK_BLOCK = "{mode: enc, encoder: sb_ecapa, emb_dim: 192}"
EMB_BLOCK = "{cache: /store/cache/spk_emb/x/MANIFEST.json, sha256: '" + "c" * 64 + "'}"


def _dump(c) -> dict:
    return c.model_dump(mode="json", by_alias=True)


@pytest.mark.parametrize(("arm", "mode", "encoder"), [(a, *v) for a, v in SPK.items()] + [(CAM, "enc", "campplus_zh")])
def test_config_spk_arm_is_round1_spk_plus_the_blocks(arm, mode, encoder):
    c = compose(f"experiment={arm}", "seed=1", *CACHE)
    a, b = _dump(c), _dump(compose("experiment=round1_spk", "seed=1"))
    assert a["model"].pop("spk_enc") == {"mode": mode, "encoder": encoder, "emb_dim": 192}
    assert a["data"].pop("spk_emb") == {"cache": "/store/cache/spk_emb/x/MANIFEST.json", "sha256": "c" * 64}
    assert a["round"] == "round3" and a["arm"] == arm
    assert {k for k in a if a[k] != b[k]} == {"arm", "round", "run_name", "run_label", "tags", "engine"}
    assert {k for k in a["engine"] if a["engine"][k] != b["engine"][k]} == {
        "run_dir",
        "run_uid",
        "experiment",
        "run_name",
    }
    ident = c.identity_config()
    assert ident["spk_emb_sha256"] == "c" * 64 and "spk_emb" not in ident["data"]
    assert ident["model"]["spk_enc"] == {"mode": mode, "encoder": encoder, "emb_dim": 192}


def test_spk_arms_are_speaker_arms():
    from matcha.engine_config import SPEAKER_ARMS, SPK_ARMS

    assert SPK_ARMS == {
        "round3_spk_enc": ("enc", "sb_ecapa"),
        "round3_spk_fused": ("fused", "sb_ecapa"),
        "round3_spk_enc_cam": ("enc", "campplus_zh"),
    }
    assert set(SPK_ARMS) <= SPEAKER_ARMS


@pytest.mark.parametrize(
    ("arm", "overrides", "match"),
    [
        ("round1_spk", [f"+model.spk_enc={SPK_BLOCK}", f"+data.spk_emb={EMB_BLOCK}"], "spk_enc"),
        ("round1_spk", [f"+data.spk_emb={EMB_BLOCK}"], "spk_emb"),
        ("round3_spk_enc", ["~model.spk_enc", *CACHE], "spk_enc"),
        ("round3_spk_enc", ["~data.spk_emb"], "spk_emb"),
        ("round3_spk_enc", ["model.spk_enc.mode=fused", *CACHE], "mode"),
        ("round3_spk_fused", ["model.spk_enc.mode=enc", *CACHE], "mode"),
        ("round3_spk_enc", ["model.spk_enc.encoder=campplus_zh", *CACHE], "encoder"),
        (CAM, ["model.spk_enc.encoder=sb_ecapa", *CACHE], "encoder"),
        ("round3_spk_enc", ["model.spk_enc.emb_dim=256", *CACHE], "emb_dim"),
        ("round3_spk_enc", ["+model.spk_enc.seed=5", *CACHE], "seed"),
        ("round3_spk_enc", ["data.n_spks=1", *CACHE], "n_spks"),
        ("round3_spk_enc", ["model.n_stress=4", "data.stress_mode=factorised", LABELS, *CACHE], "n_stress"),
        (
            "round3_spk_enc",
            ["+model.dp_stress={n: 4, dim: 64}", "data.stress_mode=factorised", LABELS, *CACHE],
            "dp_stress",
        ),
        ("round3_spk_enc", ["model.word_features.dim=768", WORD_DATA, *CACHE], "word_features"),
        ("round3_spk_enc", ["model.out_size=172", *CACHE], "out_size"),
        (
            "round3_spk_enc",
            ["data.spk_emb.cache=/store/x/manifest.json", "data.spk_emb.sha256=" + "c" * 64],
            "cache",
        ),
        ("round3_spk_enc", ["data.spk_emb.cache=/store/x/MANIFEST.json", "data.spk_emb.sha256=xyz"], "sha256"),
    ],
)
def test_config_refusals(arm, overrides, match):
    with pytest.raises(ValidationError, match=match):
        compose(f"experiment={arm}", "seed=1", *overrides)


# === Engine path, A0-A3 and K-isolation (through matcha.train_engine) =============================================


def run_train(root: Path, *overrides: str, check: bool = True):
    """``matcha.train_engine`` in a subprocess, through ``python tests/test_spk.py train`` (the hook emulated where the
    engine lacks it); CPU fp32 unless MATCHA_TEST_DEVICE=cuda."""
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    cmd = [sys.executable, str(Path(__file__)), "train", *overrides, f"run_root={root}", "run_label=run",
           "compile=false", *hw]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    if DEVICE == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    if check:
        stopped = any(o.startswith("engine.stop_after_step=") and o != "engine.stop_after_step=0" for o in overrides)
        assert res.returncode == (4 if stopped else 0), res.stdout[-3000:] + res.stderr[-6000:]
    return res


def _dir(root: Path, seed: int = SEED) -> Path:
    return root / "run" / f"seed-{seed}"


def _rows(root: Path) -> list[dict]:
    rows = [json.loads(line) for line in (_dir(root) / "metrics.jsonl").read_text().splitlines() if line]
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows]


def _final(root: Path, step: int = STEPS) -> dict:
    ckpts = _dir(root) / "checkpoints"
    last = json.loads((ckpts / "manifest.json").read_text())["generations"][-1]
    assert last["step"] == step
    return torch.load(ckpts / last["file"], map_location="cpu", weights_only=True)


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _status(root: Path) -> str:
    return json.loads((_dir(root) / "status.json").read_text())["state"]


def _gpus_per_segment(root: Path) -> set:
    return {s["n_gpus"] for s in json.loads((_dir(root) / "segments.json").read_text())}


def _check_cuda_run(root: Path, final: dict, rows: list[dict]) -> None:
    """MATCHA_TEST_DEVICE=cuda (the V100 P-gate): every run segment used one GPU, and the final GradScaler state exists
    and holds the last logged AMP scale (fp16 AMP + GradScaler, as the engine trains). Not called on the CPU."""
    assert _gpus_per_segment(root) == {1}
    assert final["scaler"] is not None and final["scaler"]["scale"] == [r for r in rows if "loss" in r][-1]["amp_scale"]


def _resume_overrides(arm: str, c: SimpleNamespace) -> list[str]:
    return [
        *spk_overrides(arm, c), "data.batch_size=2", "data.num_workers=2", *TINY, f"engine.max_steps={STEPS}",
        "engine.save_every=4", "engine.log_every=1", f"engine.validation_every={VAL_EVERY}",
    ]  # fmt: skip


@pytest.fixture(scope="module")
def controls(corpus, tmp_path_factory):
    out = {}
    for arm in SPK:
        roots = [tmp_path_factory.mktemp(f"{arm}_control_{n}") for n in "ab"]
        for r in roots:
            run_train(r, *_resume_overrides(arm, corpus))
        out[arm] = roots
    return out


@pytest.mark.parametrize("arm", list(SPK))
def test_a0_controls_match_bitwise(controls, arm):
    a, b = controls[arm]
    rows = _rows(a)
    train = [r for r in rows if "loss" in r]
    assert [r["step"] for r in train] == list(range(1, STEPS + 1))
    assert [r["step"] for r in rows if "val/loss" in r] == [VAL_EVERY]
    keys = {"spk/xref_digest", "spk/norm"} | ({"spk/res_norm"} if SPK[arm][0] == "fused" else set())
    assert all(keys <= set(r) for r in train)
    assert len({r["spk/xref_digest"] for r in train}) == STEPS  # a new draw every step
    assert all(math.isfinite(r["spk/norm"]) and r["spk/norm"] > 0 for r in train)
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    assert all(_same(fa[k], fb[k]) for k in TRAINING_STATE)
    assert fa["adapter"]["spk_ref"]["cache_manifest_sha256"]
    assert _status(a) == "finished"
    if DEVICE == "cuda":
        _check_cuda_run(a, fa, rows)


@pytest.mark.parametrize("stop_at", STOPS, ids=["mid-epoch", "epoch-boundary"])
@pytest.mark.parametrize("arm", list(SPK))
def test_a1_a3_resume_matches_uninterrupted(corpus, controls, tmp_path, arm, stop_at):
    run_train(tmp_path, *_resume_overrides(arm, corpus), f"engine.stop_after_step={stop_at}")
    assert _status(tmp_path) == "stopped" and max(r["step"] for r in _rows(tmp_path)) == stop_at
    run_train(tmp_path, *_resume_overrides(arm, corpus))
    assert _status(tmp_path) == "finished"
    ref = _rows(controls[arm][0])
    got = _rows(tmp_path)
    assert got == ref
    assert [r["spk/xref_digest"] for r in got if "loss" in r] == [r["spk/xref_digest"] for r in ref if "loss" in r]
    a, b = _final(controls[arm][0]), _final(tmp_path)
    assert all(_same(a[k], b[k]) for k in TRAINING_STATE)
    if DEVICE == "cuda":
        _check_cuda_run(tmp_path, b, got)


def _engine_overrides(arm: str, c: SimpleNamespace) -> list[str]:
    return [
        *spk_overrides(arm, c), "data.batch_size=2", "data.num_workers=0", *TINY, "engine.max_steps=2",
        "engine.log_every=1", "engine.validation_every=0",
    ]  # fmt: skip


def _adapt_overrides(arm: str, c: SimpleNamespace, base: Path) -> list[str]:
    return [
        *spk_overrides(arm, c, train=c.files["adapt_bas_10"]), "adapt=bas_10", f"engine.init_from={base}",
        "data.batch_size=2", "data.num_workers=0", *TINY, "engine.max_steps=2", "engine.export_steps=[1]",
        "engine.save_every=1", "engine.log_every=1", "engine.validation_every=1",
    ]  # fmt: skip


def _export(root: Path, step: int = 2) -> Path:
    index = json.loads((_dir(root) / "exports" / "index.json").read_text())
    (entry,) = [e for e in index["exports"] if e["step"] == step]
    return _dir(root) / "exports" / entry["file"]


@pytest.fixture(scope="module")
def engine_runs(corpus, tmp_path_factory):
    out = {}
    for arm in SPK:
        base = tmp_path_factory.mktemp(f"{arm}_base")
        run_train(base, *_engine_overrides(arm, corpus))
        adapt = tmp_path_factory.mktemp(f"{arm}_adapt")
        run_train(adapt, *_adapt_overrides(arm, corpus, _dir(base)))
        out[arm] = SimpleNamespace(base=base, adapt=adapt)
    return out


def _synth(export: Path, code: str):
    from matcha.backend import MatchaBackend

    from ro_tts_infer.contracts import SamplingSpec, SynthItem
    from ro_tts_infer.testing import TEXTS

    b = MatchaBackend()
    b.load(export, device="cpu", dtype="float32")
    row = b.export.speaker_row(code)
    item = SynthItem("spk-0001", TEXTS[0], speaker_id=row, speaker=code)
    (out,) = b.synthesise([item], SamplingSpec(seed=7, nfe=4, temperature=0.667))
    return b, row, out


@pytest.mark.parametrize("arm", list(SPK))
def test_engine_path_base_export_backend_and_synthesis(corpus, engine_runs, arm):
    from accelerate.utils import set_seed
    from matcha.backend import MatchaBackend
    from matcha.engine_config import MatchaRunConfig

    from ro_tts_infer.testing import check_backend

    path = _export(engine_runs[arm].base)
    raw = torch.load(path, weights_only=True)
    assert raw["config"]["arm"] == arm and raw["config"]["model"]["spk_enc"]["mode"] == SPK[arm][0]
    assert raw["config"]["data"]["spk_emb"]["sha256"] == corpus.sha256
    meta = raw["spk_ref"]
    assert meta["encoder"] == "sb_ecapa" and meta["revision"] == ECAPA["revision"]
    assert meta["cache_manifest_sha256"] == corpus.sha256
    for code in BASE:
        ids = sorted(r["id"] for r in corpus.rows["train"] if r["speaker"] == code)
        assert meta["rows"][code] == {"n": len(ids), "ids_sha256": ids_sha256(ids)}
    # spk_emb is built but unused: no gradient, Adam (weight_decay 0) leaves it at its init
    c = MatchaRunConfig.model_validate(raw["config"])
    with torch.random.fork_rng(devices=[]):
        set_seed(c.seed)
        init = MatchaAdapter(c, speakers=_speakers_of(path)).build_model().state_dict()
    assert torch.equal(raw["model"]["spk_emb.weight"], init["spk_emb.weight"])
    assert not torch.equal(raw["model"]["spk_proj.weight"], init["spk_proj.weight"])
    rows = [json.loads(line) for line in (_dir(engine_runs[arm].base) / "metrics.jsonl").read_text().splitlines()]
    assert len([r for r in rows if "spk/xref_digest" in r]) == 2
    summary = check_backend(MatchaBackend, path)
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
    _, row, out = _synth(path, BASE[1])
    assert row == 1 and out.failure is None and out.mel.shape[1] > 0 and np.isfinite(out.mel).all()


def _speakers_of(path: Path):
    from ro_tts_infer.export import read_export

    return read_export(path).speaker_map


@pytest.mark.parametrize("arm", list(SPK))
def test_engine_path_adaptation_export_backend_and_synthesis(corpus, engine_runs, arm):
    from matcha.backend import MatchaBackend

    from ro_tts_infer.testing import check_backend

    base = torch.load(_export(engine_runs[arm].base), weights_only=True)
    path = _export(engine_runs[arm].adapt)
    raw = torch.load(path, weights_only=True)
    n = len(BASE)
    assert raw["speaker_map"]["adapt_speaker"] == ADAPT and raw["n_spks"] == n + 1
    table = raw["model"]["spk_ref_table"]
    assert table.shape == (n + 1, 192) and torch.equal(table[:n], base["model"]["spk_ref_table"])
    assert raw["model"]["spk_emb.weight"].shape == (n + 1, 64)
    if SPK[arm][0] == "fused":
        assert raw["model"]["spk_res"].shape == (n + 1, 64)
    assert raw["spk_ref"]["rows"][ADAPT]["n"] == len(K_SET)
    for code in BASE:
        assert raw["spk_ref"]["rows"][code] == base["spk_ref"]["rows"][code]
    summary = check_backend(MatchaBackend, path)
    assert summary["items"] == 3
    _, row, out = _synth(path, ADAPT)
    assert row == n and out.failure is None and out.mel.shape[1] > 0 and np.isfinite(out.mel).all()


# --- K-isolation ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arm", list(SPK))
def test_k_isolation_a_export_row_and_ids_sha256(corpus, engine_runs, arm):
    raw = torch.load(_export(engine_runs[arm].adapt), weights_only=True)
    k_ids = sorted(r["id"] for r in corpus.rows["adapt_bas_10"])
    want = _manual_mean(_cache_vectors(corpus, "adapt_bas_950", k_ids))
    assert torch.equal(raw["model"]["spk_ref_table"][len(BASE)], want)
    assert raw["spk_ref"]["rows"][ADAPT] == {"n": len(k_ids), "ids_sha256": ids_sha256(k_ids)}
    pool_ids = sorted(r["id"] for r in corpus.rows["adapt_bas_950"])
    assert not torch.equal(want, _manual_mean(_cache_vectors(corpus, "adapt_bas_950", pool_ids)))  # not the 950 mean


@pytest.mark.parametrize("arm", list(SPK))
def test_k_isolation_b_adaptation_reads_only_the_k_set(corpus, engine_runs, arm, tmp_path, monkeypatch):
    from matcha import spk_ref
    from matcha.data.text_mel_datamodule import TextMelDataset
    from matcha.train_engine import build_engine

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    embeddings, audio, loaded = [], [], []
    vectors, get_mel, load_split = SpkEmbStore.vectors, TextMelDataset.get_mel, spk_ref._load_split

    def logged_load_split(*args, **kwargs):
        out = load_split(*args, **kwargs)
        loaded.extend(out[0] if out is not None else ())  # the ids whose embeddings the store keeps
        return out

    def logged_vectors(self, ids):
        embeddings.extend(ids)
        return vectors(self, ids)

    def logged_get_mel(self, filepath):
        audio.append(str(filepath))
        return get_mel(self, filepath)

    monkeypatch.setattr(SpkEmbStore, "vectors", logged_vectors)
    monkeypatch.setattr(TextMelDataset, "get_mel", logged_get_mel)
    monkeypatch.setattr(spk_ref, "_load_split", logged_load_split)
    over = _adapt_overrides(arm, corpus, _dir(engine_runs[arm].base))
    cfg = compose(*over, f"run_root={tmp_path}", "run_label=run", "compile=false", "engine.mixed_precision=no")
    engine = build_engine(cfg)
    assert engine.fit() == "finished"
    assert (_dir(tmp_path) / "exports" / "index.json").exists()
    k_ids = {r["id"] for r in corpus.rows["adapt_bas_10"]}
    assert set(embeddings) == k_ids  # every embedding read is a K-set row
    assert sorted(loaded) == sorted(k_ids) and engine.adapter.spk.store.ids == k_ids  # and the only ones loaded
    k_audio = {r["audio"] for r in corpus.rows["adapt_bas_10"]}
    val_audio = {r["audio"] for r in corpus.rows["val"]}
    assert audio and set(audio) <= k_audio | val_audio
    assert {a for a in audio if a in k_audio} == k_audio  # the training reads are the K-set's
    adapt_pool = {r["audio"] for r in corpus.rows["adapt_bas_950"]}
    assert not (set(audio) & (adapt_pool - k_audio))


@pytest.mark.parametrize("arm", list(SPK))
def test_k_isolation_c_k0_parts_build_the_adaptation_start(corpus, engine_runs, arm, tmp_path, monkeypatch):
    """The K = 0 export's model, built from ``k0_parts`` the way ``scripts/spk_k0_export.py`` builds it
    (contract/spk-engine c3c2665: check_init, set_seed(effective_init_seed), build_model, init_weights), equals the
    adaptation engine's model before its first optimiser step, bitwise."""
    from accelerate.utils import set_seed
    from matcha.train_engine import build_engine, k0_parts

    from ro_tts_train.init_from import resolve_init

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    over = [*_adapt_overrides(arm, corpus, _dir(engine_runs[arm].base)), "compile=false", "engine.mixed_precision=no"]
    cfg, adapter, identity, resolved = k0_parts([*over, f"run_root={tmp_path / 'k0'}", "run_label=run"])
    assert adapter.spk.store.ids == {r["id"] for r in corpus.rows["adapt_bas_10"]}
    state = torch.load(resolve_init(cfg.init_from)[0], map_location="cpu", weights_only=True)
    adapter.check_init(state)
    with torch.random.fork_rng(devices=[]):
        set_seed(cfg.effective_init_seed)
        model = adapter.build_model()
        adapter.init_weights(model, state)
    k0 = model.state_dict()
    engine = build_engine(compose(*over, f"run_root={tmp_path / 'adapt'}", "run_label=run"))
    start = engine.unwrapped.state_dict()
    assert list(k0) == list(start) and all(torch.equal(k0[k], start[k]) for k in k0)
    assert identity["config_sha256"] == engine.identity["config_sha256"] and resolved["arm"] == arm
    k_ids = sorted(r["id"] for r in corpus.rows["adapt_bas_10"])
    assert torch.equal(k0["spk_ref_table"][len(BASE)], _manual_mean(_cache_vectors(corpus, "adapt_bas_950", k_ids)))
    if SPK[arm][0] == "fused":
        assert not k0["spk_res"][len(BASE)].any()
    assert adapter.export_state()["spk_ref"]["rows"][ADAPT] == {"n": len(k_ids), "ids_sha256": ids_sha256(k_ids)}


def test_k_isolation_d_pools_are_the_train_manifests(corpus):
    _, ad, _, _, _ = build("round3_spk_enc", corpus, *TINY)
    index = {s: i for i, s in enumerate(BASE)}
    assert ad.spk.sampler.pools == _pools(corpus.rows["train"], index)
    pooled = {i for pool in ad.spk.sampler.pools.values() for i in pool}
    others = {r["id"] for k in ("val", "adapt_bas_950") for r in corpus.rows[k]}
    assert not pooled & others
    from ro_tts_data.speakers import SpeakerMap

    with pytest.raises(ValueError, match="already in the base map"):
        SpeakerMap.build(BASE, n_spks=len(BASE), adapt_speaker=BASE[0])


def _other_cache_base(engine_runs, tmp_path) -> tuple[Path, dict]:
    base = torch.load(_export(engine_runs["round3_spk_enc"].base), weights_only=True)
    base["spk_ref"] = base["spk_ref"] | {"cache_manifest_sha256": "e" * 64}
    bad = tmp_path / "other-cache.pt"
    torch.save(base, bad)
    return bad, base


def test_adaptation_set_up_refuses_a_base_from_another_cache(corpus, engine_runs, tmp_path):
    from matcha.train_engine import speaker_encoder, speaker_map

    bad, _ = _other_cache_base(engine_runs, tmp_path)
    cfg = compose(*_adapt_overrides("round3_spk_enc", corpus, bad), f"run_root={tmp_path}", "run_label=run")
    with pytest.raises(ValueError, match="cache_manifest_sha256"):
        speaker_encoder(cfg, speaker_map(cfg))


def test_check_init_refuses_a_base_from_another_cache(corpus, engine_runs, tmp_path):
    from matcha.train_engine import speaker_encoder, speaker_map

    good = _dir(engine_runs["round3_spk_enc"].base)
    cfg = compose(*_adapt_overrides("round3_spk_enc", corpus, good), f"run_root={tmp_path}", "run_label=run")
    speakers = speaker_map(cfg)
    adapter = MatchaAdapter(cfg, speakers=speakers, spk=speaker_encoder(cfg, speakers))
    adapter.check_init(torch.load(_export(engine_runs["round3_spk_enc"].base), weights_only=True))  # the real base
    _, other = _other_cache_base(engine_runs, tmp_path)
    with pytest.raises(ValueError, match=r"data\.spk_emb\.sha256"):
        adapter.check_init(other)


def test_base_set_up_refuses_a_train_manifest_the_cache_was_not_built_from(corpus, tmp_path):
    from matcha.train_engine import speaker_encoder, speaker_map

    fewer = _write_jsonl(tmp_path / "train_fewer.jsonl", corpus.rows["train"][:-1])  # every row cached, one missing
    cfg = compose(*spk_overrides("round3_spk_enc", corpus, train=fewer))
    with pytest.raises(ValueError, match="no split built from this train manifest"):
        speaker_encoder(cfg, speaker_map(cfg))


def test_base_training_is_refused_without_the_engine_hook(corpus, tmp_path, monkeypatch):
    from matcha.train_engine import build_engine

    from ro_tts_train import TrainAdapter

    monkeypatch.delattr(TrainAdapter, "begin_step", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cpu = ["compile=false", "engine.mixed_precision=no"]  # so only the hook refusal can stop the build
    cfg = compose(*_engine_overrides("round3_spk_enc", corpus), *cpu, f"run_root={tmp_path}", "run_label=run")
    with pytest.raises(RuntimeError, match="begin_step"):
        build_engine(cfg)
    assert not _dir(tmp_path).exists()


def test_a_pool_of_one_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        XRefSampler({0: ("only",), 1: ("a", "b")})


# === CLI (the second process for X(i), and training with the hook) =================================================

if __name__ == "__main__":
    import runpy

    command, args = sys.argv[1], sys.argv[2:]
    if command == "xref":
        print(xref_record(Path(args[0])))
    elif command == "train":
        install_engine_hook()
        sys.argv = [sys.argv[0], *args]
        runpy.run_module("matcha.train_engine", run_name="__main__", alter_sys=True)
    else:
        raise SystemExit(f"unknown command {command!r}")
