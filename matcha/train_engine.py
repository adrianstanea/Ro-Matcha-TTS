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

from matcha.adapter import MatchaAdapter, file_sha256
from matcha.engine_config import MatchaRunConfig

ROOT = Path(__file__).resolve().parents[1]


def load_config(cfg: DictConfig) -> MatchaRunConfig:
    container = OmegaConf.to_container(cfg, resolve=True)
    container.pop("hydra", None)  # present only with return_hydra_config
    return MatchaRunConfig.model_validate(container)


def build_engine(cfg: MatchaRunConfig, adapter_cls: type[MatchaAdapter] = MatchaAdapter):
    """Data, adapter, identity and the engine (which builds the model: create it before any CUDA work)."""
    from ro_tts_train import Engine, run_identity  # pylint: disable=import-outside-toplevel

    from matcha.data.text_mel_datamodule import TextMelBatchCollate  # pylint: disable=import-outside-toplevel

    if cfg.compile:
        import torch._inductor.config as inductor_config  # pylint: disable=import-outside-toplevel

        # PyTorch 2.6 Inductor emits a fractional index into Triton when it splits a reduction over a
        # dynamic length (decoder GroupNorm), which fails to compile on this stack (docs/ROUND1.md 8).
        inductor_config.split_reductions = False

    datamodule = hydra.utils.instantiate(cfg.data.model_dump(by_alias=True))
    datamodule.setup()
    collate = TextMelBatchCollate(cfg.data.n_spks)
    adapter = adapter_cls(cfg, val_dataset=datamodule.validset, collate_fn=collate)
    init_sha256 = file_sha256(adapter.init_path) if adapter.init_path else None
    identity = run_identity(cfg.identity_config(init_sha256), str(ROOT), cfg.data.train_filelist_path)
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
    params = cfg.model_dump(mode="json", by_alias=True)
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
