"""Train Matcha-TTS on the shared accelerate engine (ADR 0017). Every Round arm trains through here.

    python -m matcha.train_engine experiment=round1 seed=1
    python -m matcha.train_engine experiment=round1 adapt=bas_10 \
        engine.init_from=/store/runs/matcha/round1-baseline/seed-1 seed=1

Hydra composes ``configs/train_engine.yaml``; ``MatchaRunConfig`` validates the resolved config; the engine
then runs it with exact resume (rerun the same command), MLflow tracking (``MLFLOW_TRACKING_URI``) and
the run identity. ``engine.init_from`` (a finished base run dir, or a file; ``EngineConfig.init_from``) is
resolved, pinned into the run dir and loaded by the engine before compile and the optimizer;
``engine.init_from_sha256`` optionally names the weights expected there. The run-level overrides are the
same keys as Grad-TTS's: ``seed``, ``adapt``, ``engine.run_dir``, ``engine.run_uid``, ``engine.max_steps``,
``engine.max_gpu_hours``, ``engine.export_steps``, ``engine.init_from``, ``engine.init_from_sha256``.
``matcha/train.py`` (Lightning) is legacy, kept as the porting-gate reference.
S2 (round2_s2, research/26 A4 and A15): ``data.stress_labels={sidecar:'<path>',sha256:'<hex>'}`` names the A4′
labeller sidecar; the datamodule reads it once (sha256 checked) and both datasets take their stress ids (0-3, 3
unknown) from its labels; the adapter checks its 4 ids against ``model.n_stress_ids``. S5 (round2_s5 = R1-spk plus
stress ids into the duration predictor only, research/35 §2) reads the same sidecar; its ids fit the DP embedding
(``n_stress_ids`` = ``dp_stress.n``), not ``n_stress`` (0).
SPK (round3_spk_enc, round3_spk_fused, round3_spk_enc_cam; research/35 §7, SPK brief §3-§4):
``data.spk_emb={cache:'<.../MANIFEST.json>',sha256:'<hex>'}`` names the frozen speaker-embedding cache; it is loaded and
checked once (:func:`speaker_encoder`), a base run's train items carry their ids (``with_ids``) for the adapter's
x_ref draws, and a base run needs the engine's ``begin_step`` hook.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from matcha.adapter import MatchaAdapter, check_base
from matcha.engine_config import MatchaRunConfig
from matcha.spk_ref import SpkEmbStore, SpkRun, prepare, spk_meta_of
from ro_tts_data.contracts import read_manifest_rows
from ro_tts_data.speakers import SpeakerMap, manifest_speakers
from ro_tts_train.init_from import INIT_FILE, INIT_META, resolve_init

ROOT = Path(__file__).resolve().parents[1]


def load_config(cfg: DictConfig) -> MatchaRunConfig:
    container = OmegaConf.to_container(cfg, resolve=True)
    container.pop("hydra", None)  # present only with return_hydra_config
    return MatchaRunConfig.model_validate(container)


def base_state(cfg: MatchaRunConfig) -> dict:
    """The ``init_from`` source as the engine will load it, memory-mapped (the weights aren't read): the copy
    pinned in the run dir once there is one (so a restart doesn't need the base again), else the resolved
    source (a finished run dir's final export or checkpoint, checksum checked)."""
    run_dir = Path(cfg.engine.run_dir)
    path = run_dir / INIT_FILE if (run_dir / INIT_META).exists() else resolve_init(cfg.engine.init_from)[0]
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def speaker_map(cfg: MatchaRunConfig) -> SpeakerMap | None:
    """R1-spk: the frozen speaker map, checked against n_spks and the validation speakers. A base run builds
    it from its training manifest; an adaptation keeps its base's map and appends its one speaker (the mean
    row). A base that doesn't fit the arm is refused here, before any data is read (``check_base``; the
    adapter's ``check_init`` repeats the checks on the state the engine actually loads). None for the arms
    without speaker ids."""
    base_map = check_base(cfg, base_state(cfg)) if cfg.engine.init_from is not None else None
    if cfg.model.n_spks == 1:
        return None
    train = manifest_speakers(cfg.data.train_filelist_path)
    adapt = None
    if base_map is not None:
        if len(set(train)) != 1:
            n = len(set(train))
            raise ValueError(f"an adaptation set must hold one speaker, {cfg.data.train_filelist_path} has {n}")
        train, adapt = base_map.speakers, train[0]
    return SpeakerMap.build(
        train,
        n_spks=cfg.model.n_spks,
        val_speakers=manifest_speakers(cfg.data.valid_filelist_path),
        adapt_speaker=adapt,
    )


def speaker_encoder(cfg: MatchaRunConfig, speakers: SpeakerMap) -> SpkRun:
    """SPK: the checked speaker-embedding cache and what the run takes from it (``matcha.spk_ref.prepare``). A base run
    gets its table rows and x_ref pools from its train manifest; an adaptation reads only its K-set's embeddings (ē_K),
    and refuses a base that records another cache (the base's ``spk_ref``)."""
    data = cfg.data
    path = Path(data.train_filelist_path)
    rows = [r.model_dump() for r in read_manifest_rows(path)]
    if cfg.engine.init_from is None:
        store = SpkEmbStore.load(data.spk_emb.cache, data.spk_emb.sha256, cfg.model.spk_enc.encoder)
        return prepare(store, rows, speakers, train_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    base_meta = spk_meta_of(base_state(cfg))
    if base_meta is None:
        raise ValueError(f"init_from {cfg.engine.init_from} records no spk_ref: not a base of an SPK arm")
    k_set = [r["id"] for r in rows]  # K-isolation: no other embedding of the speaker is kept (brief §6)
    store = SpkEmbStore.load(data.spk_emb.cache, data.spk_emb.sha256, cfg.model.spk_enc.encoder, only_ids=k_set)
    return prepare(store, rows, speakers, base_meta=base_meta)


def build_datamodule(cfg: MatchaRunConfig, speakers: SpeakerMap | None, with_ids: bool = False):
    """``with_ids`` (SPK base training): items carry their manifest ids, for the adapter's x_ref draws. ``data.spk_emb``
    is :func:`speaker_encoder`'s, not the datamodule's."""
    extra = {"with_ids": True} if with_ids else {}  # every other run: the instantiation as before
    data = cfg.data.model_dump(by_alias=True)
    data.pop("spk_emb", None)
    datamodule = hydra.utils.instantiate(data, speaker_map=speakers.index if speakers else None, **extra)
    datamodule.setup()
    return datamodule


def refuse_multi_process(cfg: MatchaRunConfig) -> None:
    """D1 (THESIS sign-off condition 1c, D1 brief §3.2): a D1 arm trains in one process. ``proj_w`` stays built and
    gets no gradient, which DDP would reject (or need ``find_unused_parameters``, which nobody chose): stop instead, so
    that THESIS is asked first. ``WORLD_SIZE`` is what ``torchrun`` and ``accelerate launch`` set. Training only:
    loading a D1 export for inference is not refused."""
    if cfg.model.duration_predictor is None:
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world = max(world, torch.distributed.get_world_size())
    if world > 1:
        raise RuntimeError(f"D1 trains in one process (D1 brief §3.2, THESIS condition 1c); world size is {world}")


def refuse_without_begin_step(cfg: MatchaRunConfig) -> None:
    """SPK base training keys its x_ref draws on the engine's step, which only ``TrainAdapter.begin_step`` (umbrella
    ``ro_tts_train``, SPK brief §3.2) delivers: refuse before any data is read if the installed engine lacks it. Only
    the class attribute is checked; an engine that defines the hook but never calls it is caught at the first step,
    where ``MatchaAdapter.add_spk_ref`` refuses a missing step."""
    from ro_tts_train import TrainAdapter  # pylint: disable=import-outside-toplevel

    if cfg.model.spk_enc is not None and cfg.engine.init_from is None and "begin_step" not in vars(TrainAdapter):
        raise RuntimeError(
            f"arm {cfg.arm}: base training draws x_ref per (seed, step, item) and needs the engine's "
            "TrainAdapter.begin_step hook, which the installed ro_tts_train lacks"
        )


def build_engine(cfg: MatchaRunConfig, adapter_cls: type[MatchaAdapter] = MatchaAdapter):
    """Data, adapter, identity and the engine (which builds the model: create it before any CUDA work)."""
    from matcha.data.text_mel_datamodule import TextMelBatchCollate  # pylint: disable=import-outside-toplevel
    from ro_tts_train import Engine, run_identity  # pylint: disable=import-outside-toplevel

    refuse_multi_process(cfg)  # first: before any data is read
    if cfg.compile:
        import torch._inductor.config as inductor_config  # pylint: disable=import-outside-toplevel

        # PyTorch 2.6 Inductor emits a fractional index into Triton when it splits a reduction over a
        # dynamic length (decoder GroupNorm), which fails to compile on this stack (docs/ROUND1.md 8).
        inductor_config.split_reductions = False

    refuse_without_begin_step(cfg)
    speakers = speaker_map(cfg)
    spk = speaker_encoder(cfg, speakers) if cfg.model.spk_enc is not None else None
    datamodule = build_datamodule(cfg, speakers, with_ids=spk is not None and spk.sampler is not None)
    collate = TextMelBatchCollate(cfg.data.n_spks)
    adapter = adapter_cls(
        cfg,
        val_dataset=datamodule.validset,
        collate_fn=collate,
        speakers=speakers,
        stress_labels=datamodule.trainset.stress_labels,  # S2: the A4′ sidecar the datamodule loaded (or None)
        spk=spk,  # SPK: the checked cache, table rows, x_ref pools (or None)
    )
    speaker_state = speakers.state() if speakers else None
    identity = run_identity(cfg.identity_config(speaker_state), str(ROOT), cfg.data.train_filelist_path)
    tags = {
        "model": "matcha",
        "arm": cfg.arm,
        "seed": cfg.seed,
        "round": cfg.round,
        "adapt": cfg.adaptation or "none",  # the Grad-TTS tag name
        "init_sha256": "none",  # set below from the engine's pinned init_from
        "umbrella_sha": os.environ.get("RO_TTS_UMBRELLA_SHA", "unknown"),
        "code_commit": identity["code_commit"],
        "train_manifest_sha256": identity["train_manifest_sha256"],
        "image": identity["image"],
        "torch": identity["torch"],
        "deterministic": cfg.engine.deterministic,
        "compile": cfg.compile,
        "mixed_precision": cfg.engine.mixed_precision,
        "trainer": "ro_tts_train.engine",
        "tags": ",".join(cfg.tags),
    }
    resolved = cfg.model_dump(mode="json", by_alias=True)
    params = resolved | (speaker_state or {})
    if spk is not None:  # SPK: the cache's identity in MLflow (the embeddings themselves never go there)
        params["spk_emb_manifest_sha256"] = spk.store.manifest_sha256
    engine = Engine(
        cfg.engine_config(),
        adapter,
        datamodule.trainset,
        collate,
        identity=identity,
        params=params,
        tags=tags,
        resolved_config=resolved,
    )
    tags["init_sha256"] = engine.identity.get("init_from_sha256") or "none"  # MLflow opens in fit()
    return engine


def k0_parts(overrides: list[str]):
    """The pieces of the K = 0 export (SPK brief §3.6, F7) for the umbrella's ``scripts/spk_k0_export.py`` (its
    ``--parts`` default): ``(EngineConfig, adapter, identity, resolved config)`` of the ``adapt=<s>_10`` run the Hydra
    ``overrides`` name, built as :func:`build_engine` builds them, without the data loaders (the identity hashes the
    K-set manifest; the adapter's set-up reads only the K-set's embeddings)."""
    from hydra import compose, initialize_config_dir  # pylint: disable=import-outside-toplevel

    from ro_tts_train import run_identity  # pylint: disable=import-outside-toplevel

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(compose("train_engine.yaml", overrides=list(overrides)))
    if cfg.model.spk_enc is None or cfg.engine.init_from is None:
        raise ValueError(
            f"arm {cfg.arm}: the K = 0 export is of an SPK adaptation (model.spk_enc and engine.init_from)"
        )
    speakers = speaker_map(cfg)
    adapter = MatchaAdapter(cfg, speakers=speakers, spk=speaker_encoder(cfg, speakers))
    identity = run_identity(cfg.identity_config(speakers.state()), str(ROOT), cfg.data.train_filelist_path)
    return cfg.engine_config(), adapter, identity, cfg.model_dump(mode="json", by_alias=True)


# Process exit code per Engine.fit() result: the queue records exit 0 as done and starts --after stages, so a
# capped ("budget") or SIGTERM-stopped ("stopped") run must not exit 0 (research/30 audit CR3). status.json and
# segments.json keep the details; a resumable stop is not a failure, it just isn't "done".
EXIT_CODES = {"finished": 0, "budget": 3, "stopped": 4}


def exit_code(result: str) -> int:
    """0 for a finished run, 3 for a GPU-budget stop, 4 for a signal or stop_after_step stop."""
    return EXIT_CODES[result]


@hydra.main(version_base="1.3", config_path="../configs", config_name="train_engine.yaml")
def main(cfg: DictConfig) -> None:
    run_cfg = load_config(cfg)
    engine = build_engine(run_cfg)
    result = engine.fit()
    if torch.cuda.is_available():
        print(f"[matcha.train_engine] peak CUDA memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"[matcha.train_engine] {result} at step {engine.step}")
    # One run per process (the queue, ro_tts_run). Under a Hydra `-m` multirun this SystemExit, a 0 included, is not
    # caught as a job failure: it ends the whole sweep after the first job. Sweeps go through the queue instead
    # (audit nit N6).
    sys.exit(exit_code(result))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
