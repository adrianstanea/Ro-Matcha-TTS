# LEGACY: Round arms train through matcha/train_engine.py (shared accelerate engine, ADR 0017). This Lightning
# entry point is kept only as the verified reference for the porting gate (tests/test_engine_port.py).
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
from hydra.core.hydra_config import HydraConfig
import lightning as L
import rootutils
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

from matcha import utils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #


log = utils.get_pylogger(__name__)


@utils.task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")  # pylint: disable=protected-access
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")  # pylint: disable=protected-access
    model: LightningModule = hydra.utils.instantiate(cfg.model)
    if cfg.get("compile"):
        # Opt-in torch.compile of the encoder and decoder network forwards (dynamic shapes for variable
        # utterance lengths). Compiling `forward` rather than the module keeps state_dict keys unchanged,
        # so compiled and eager checkpoints are interchangeable. MAS (Cython) stays outside the graphs.
        import torch  # pylint: disable=import-outside-toplevel
        import torch._inductor.config as inductor_config  # pylint: disable=import-outside-toplevel

        # PyTorch 2.6 Inductor emits a fractional index (e.g. 1/57) into Triton when it splits a
        # reduction over a dynamic length (decoder GroupNorm), which fails to compile on this stack.
        inductor_config.split_reductions = False
        model.encoder.forward = torch.compile(model.encoder.forward, dynamic=True)
        model.decoder.estimator.forward = torch.compile(model.decoder.estimator.forward, dynamic=True)
        log.info("torch.compile enabled for encoder and decoder estimator")

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = utils.instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    plugins, ckpt_path = [], cfg.get("ckpt_path")
    resume_dir = cfg.get("resume_dir")
    if cfg.get("arm") and not resume_dir:
        raise SystemExit(f"experiment arm {cfg.arm} trains through the engine: python -m matcha.train_engine "
                         f"experiment={cfg.arm} (the Lightning reference is experiment=lightning/{cfg.arm})")
    if resume_dir:
        # Round 1-3 exact resume (docs/ROUND1.md in the dissertation repo, ADR 0013)
        from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel
        from ro_tts_train import RunTracker, experiment_name, run_identity  # pylint: disable=import-outside-toplevel

        from matcha.utils.resumable import ResumeCallback, StoreCheckpointIO, write_status

        io = StoreCheckpointIO(f"{resume_dir}/checkpoints", run_uid=f"matcha-{cfg.run_name}-seed{cfg.seed}")
        plugins.append(io)
        identity_cfg = OmegaConf.to_container(
            OmegaConf.create({"model": cfg.model, "data": cfg.data, "seed": cfg.seed,
                              "max_steps": cfg.trainer.max_steps, "precision": cfg.trainer.precision}),
            resolve=True)
        identity = run_identity(identity_cfg, str(Path(__file__).resolve().parents[1]), cfg.data.train_filelist_path)
        ckpt_path = io.latest_checkpoint() or ckpt_path

        # MLflow (ADR 0004): one run per resume_dir; its id lives in run.json and in every checkpoint.
        import os  # pylint: disable=import-outside-toplevel

        import torch  # pylint: disable=import-outside-toplevel

        if ckpt_path and os.environ.get("MLFLOW_TRACKING_URI") and not Path(resume_dir, "run.json").exists():
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=True).get("ro_tts", {})
            if saved.get("mlflow_run_id") is None:
                raise SystemExit("this run's checkpoints were made without MLflow tracking; "
                                 "unset MLFLOW_TRACKING_URI to resume it")
        arm = cfg.get("experiment_arm") or HydraConfig.get().runtime.choices.get("experiment", "unknown")
        tracker = RunTracker.open(
            resume_dir, experiment_name("matcha", arm), f"matcha-{arm}-seed{cfg.seed}", params=identity_cfg,
            tags={"model": "matcha", "arm": arm, "seed": cfg.seed, "round": arm.split("_", 1)[0],
                  "umbrella_sha": os.environ.get("RO_TTS_UMBRELLA_SHA", "unknown"),
                  "code_commit": identity["code_commit"], "train_manifest_sha256": identity["train_manifest_sha256"],
                  "image": identity["image"], "torch": identity["torch"],
                  "deterministic": cfg.trainer.get("deterministic"), "compile": bool(cfg.get("compile"))})
        identity["mlflow_run_id"] = tracker.run_id
        if not ckpt_path:
            tracker.log_text(OmegaConf.to_yaml(cfg, resolve=True), "config/config.yaml")
            tracker.log_dict(identity, "config/identity.json")
        import atexit  # pylint: disable=import-outside-toplevel

        atexit.register(lambda: tracker.close("FAILED") if tracker.enabled else None)  # crash -> FAILED
        for cb in callbacks:
            if isinstance(cb, ResumeCallback):
                cb.identity = identity
                cb.tracker = tracker
        log.info(f"Resume dir {resume_dir}; starting from {ckpt_path or 'scratch'}")
        write_status(resume_dir, state="running", ckpt=ckpt_path)

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")  # pylint: disable=protected-access
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger, plugins=plugins)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        if resume_dir:
            stopped = any(getattr(cb, "stop", None) and cb.stop.requested for cb in callbacks)
            write_status(resume_dir, state="stopped" if stopped else "finished", step=trainer.global_step)
            tracker.close("KILLED" if stopped else "FINISHED")

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    utils.extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = utils.get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
