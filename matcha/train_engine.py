"""Train Matcha-TTS on the shared accelerate engine (ADR 0017). Every Round arm trains through here.

    python -m matcha.train_engine experiment=round1 seed=1
    python -m matcha.train_engine experiment=round1 adapt=bas_10 \
        init_from=/store/runs/matcha/round1-baseline/seed-1 seed=1

Hydra composes ``configs/train_engine.yaml``; ``MatchaRunConfig`` validates the resolved config; the engine
then runs it with exact resume (rerun the same command), MLflow tracking (``MLFLOW_TRACKING_URI``) and
the run identity. ``matcha/train.py`` (Lightning) is legacy, kept as the porting-gate reference.
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from matcha.adapter import MatchaAdapter, base_speaker_map, resolve_init
from matcha.engine_config import SPEAKER_ARMS, MatchaRunConfig
from matcha.speakers import SpeakerMap, manifest_speakers

ROOT = Path(__file__).resolve().parents[1]


def load_config(cfg: DictConfig) -> MatchaRunConfig:
    container = OmegaConf.to_container(cfg, resolve=True)
    container.pop("hydra", None)  # present only with return_hydra_config
    return MatchaRunConfig.model_validate(container)


def speaker_map(cfg: MatchaRunConfig, init_path: Path | None = None) -> SpeakerMap | None:
    """R1-spk: the frozen speaker map, checked against n_spks and the validation speakers. A base run builds
    it from its training manifest; an adaptation keeps its base's map and appends its one speaker (the mean
    row). A base is refused when it doesn't match the arm: a speaker arm needs a base with a speaker map, the
    other arms refuse one. None for the arms without speaker ids. ``init_path``: the resolved base file
    (resolved here from ``cfg.init_from`` when not given)."""
    base_map = None
    if cfg.init_from is not None:
        base_map = base_speaker_map(init_path or resolve_init(cfg.init_from)[0])
        if (base_map is not None) != (cfg.arm in SPEAKER_ARMS):
            what = "has a speaker map (a speaker-id base)" if base_map else "has no speaker map"
            raise ValueError(f"init_from {cfg.init_from} {what}: not a base for arm {cfg.arm}")
        if base_map is not None and base_map.adapt_speaker is not None:
            raise ValueError(f"init_from {cfg.init_from} is an adaptation of {base_map.adapt_speaker!r}, not a base")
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


def build_datamodule(cfg: MatchaRunConfig, speakers: SpeakerMap | None):
    datamodule = hydra.utils.instantiate(
        cfg.data.model_dump(by_alias=True), speaker_map=speakers.index if speakers else None
    )
    datamodule.setup()
    return datamodule


def build_engine(cfg: MatchaRunConfig, adapter_cls: type[MatchaAdapter] = MatchaAdapter):
    """Data, adapter, identity and the engine (which builds the model: create it before any CUDA work)."""
    from ro_tts_train import Engine, run_identity  # pylint: disable=import-outside-toplevel

    from matcha.data.text_mel_datamodule import TextMelBatchCollate  # pylint: disable=import-outside-toplevel

    if cfg.compile:
        import torch._inductor.config as inductor_config  # pylint: disable=import-outside-toplevel

        # PyTorch 2.6 Inductor emits a fractional index into Triton when it splits a reduction over a
        # dynamic length (decoder GroupNorm), which fails to compile on this stack (docs/ROUND1.md 8).
        inductor_config.split_reductions = False

    init = resolve_init(cfg.init_from) if cfg.init_from else None
    speakers = speaker_map(cfg, init[0] if init else None)
    datamodule = build_datamodule(cfg, speakers)
    collate = TextMelBatchCollate(cfg.data.n_spks)
    adapter = adapter_cls(cfg, val_dataset=datamodule.validset, collate_fn=collate, speakers=speakers, init=init)
    init_sha256 = adapter.init_sha256
    speaker_state = speakers.state() if speakers else None
    identity = run_identity(
        cfg.identity_config(init_sha256, speaker_state), str(ROOT), cfg.data.train_filelist_path
    )
    tags = {
        "model": "matcha",
        "arm": cfg.arm,
        "seed": cfg.seed,
        "round": cfg.round,
        "adaptation": cfg.adaptation or "none",
        "init_sha256": init_sha256 or "none",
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
    params = cfg.model_dump(mode="json", by_alias=True) | (speaker_state or {})
    return Engine(
        cfg.engine_config(), adapter, datamodule.trainset, collate, identity=identity, params=params, tags=tags
    )


@hydra.main(version_base="1.3", config_path="../configs", config_name="train_engine.yaml")
def main(cfg: DictConfig) -> None:
    run_cfg = load_config(cfg)
    engine = build_engine(run_cfg)
    result = engine.fit()
    if torch.cuda.is_available():
        print(f"[matcha.train_engine] peak CUDA memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"[matcha.train_engine] {result} at step {engine.step}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
