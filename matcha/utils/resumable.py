"""Exact-resume support for Lightning training (dissertation repo: docs/ROUND1.md, ADR 0013).

- ``StoreCheckpointIO`` routes every Lightning save through ``ro_tts_train.CheckpointStore``:
  atomic publish, checksums, a manifest with two verified generations, fallback, and
  ``weights_only=True`` loading. OmegaConf containers are converted to plain types first.
- ``ResumeCallback`` saves every ``save_every_n_steps`` optimizer steps and on SIGTERM/SIGINT.
  It records the number of batches actually *consumed* in the epoch (the sampler and workers
  run ahead of the loop), every RNG state and the run identity, and reseeds all RNGs from
  (seed, global step) at the start of each training step.
- ``latest_checkpoint`` returns the newest verified checkpoint path for ``trainer.fit``.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lightning.pytorch import Callback
from lightning.pytorch.plugins.io import CheckpointIO
from omegaconf import DictConfig, ListConfig, OmegaConf

from ro_tts_train import CheckpointStore, GracefulStop, capture_rng, check_identity


_SAFE_SCALARS = (bool, int, float, complex, bytes, type(None))


def _plain(obj: Any) -> Any:
    """Convert to types that ``torch.load(weights_only=True)`` accepts.

    Tensors, primitives and containers are kept. Anything else (e.g. the ``functools.partial``
    optimizer in Matcha's hyper-parameters, which resuming doesn't use) is stored as its repr.
    """
    if isinstance(obj, (DictConfig, ListConfig)):
        return _plain(OmegaConf.to_container(obj, resolve=True))
    if isinstance(obj, torch.Tensor) or isinstance(obj, (torch.dtype, torch.device)):
        return obj
    if isinstance(obj, str):
        return str(obj)  # also turns str subclasses such as TorchVersion into plain str
    if isinstance(obj, _SAFE_SCALARS):
        return obj
    if isinstance(obj, dict):
        return type(obj)((k, _plain(v)) for k, v in obj.items()) if type(obj) in (dict, OrderedDict) else \
            {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        items = [_plain(v) for v in obj]
        return items if isinstance(obj, (list, set)) else tuple(items)
    return repr(obj)


class StoreCheckpointIO(CheckpointIO):
    def __init__(self, dirpath: str, run_uid: str, keep: int = 2) -> None:
        self.store = CheckpointStore(dirpath, run_uid, keep)

    def save_checkpoint(self, checkpoint: dict, path, storage_options=None) -> None:  # noqa: ARG002
        self.store.save(_plain(checkpoint), int(checkpoint["global_step"]))

    def load_checkpoint(self, path, map_location=None) -> dict:
        return torch.load(path, map_location=map_location or "cpu", weights_only=True)

    def remove_checkpoint(self, path) -> None:  # rotation is handled by the store
        pass

    def latest_checkpoint(self) -> str | None:
        _, gen = self.store.load_latest()
        return str(self.store.dir / gen["file"]) if gen else None

    def teardown(self) -> None:
        self.store.close()


class ResumeCallback(Callback):
    """Periodic/SIGTERM saves with the consumed-batch position; per-step RNG reseeding.

    Every training step starts by reseeding Python, NumPy and torch (CPU and CUDA) from
    ``(seed, global_step)``. A step's randomness is then a function of the step alone, so
    validation, the sanity check, epoch-end hooks or a restart can't shift it. The full RNG state
    is still stored in each checkpoint for the record.
    """

    def __init__(self, save_every_n_steps: int = 5000, seed: int = 0, stop_after_step: int = 0,
                 metrics_file: str | None = None):
        self.save_every = save_every_n_steps
        self.seed = seed
        self.stop_after = stop_after_step
        self.metrics_file = metrics_file
        self.identity: dict | None = None
        self.tracker = None  # ro_tts_train.RunTracker, set by train.py
        self.stop = GracefulStop()
        self._epoch: int | None = None
        self._consumed = 0
        self._resume_pos: dict | None = None
        self._save_at_epoch_end = False

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        checkpoint["ro_tts"] = {"rng": capture_rng(), "identity": self.identity, "seed": self.seed,
                                "mlflow_run_id": (self.identity or {}).get("mlflow_run_id"),
                                "sampler": {"epoch": trainer.current_epoch, "consumed": self._consumed,
                                            "batches_per_epoch": int(trainer.num_training_batches)}}

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        state = checkpoint["ro_tts"]
        if self.identity is not None:
            check_identity(state["identity"], self.identity)
        pos = dict(state["sampler"])
        if pos["consumed"] >= pos.get("batches_per_epoch", float("inf")):
            pos = {"epoch": pos["epoch"] + 1, "consumed": 0}  # saved at epoch end: start the next epoch
        self._resume_pos = pos
        # read by TextMelDataModule.train_dataloader(), which Lightning calls after this hook
        trainer.datamodule.train_sampler_position = {"epoch": pos["epoch"], "consumed": pos["consumed"]}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        s = (self.seed * 1_000_003 + trainer.global_step) % (2**63)
        random.seed(s)
        np.random.seed(s % (2**32))
        torch.manual_seed(s)  # also seeds every CUDA device

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        epoch = trainer.current_epoch
        if epoch != self._epoch:
            self._epoch = epoch
            pos = self._resume_pos
            self._consumed = pos["consumed"] if pos and pos["epoch"] == epoch else 0
            self._resume_pos = None
        self._consumed += 1
        step = trainer.global_step
        if self.metrics_file:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            with open(self.metrics_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss), "time": time.time()}) + "\n")
        if self.tracker is not None:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            self.tracker.log_metrics({"train/loss": float(loss)}, step)
        if self.stop_after and step == self.stop_after:
            self.stop.requested = True
        last = trainer.max_steps > 0 and step >= trainer.max_steps
        if step % self.save_every == 0 or self.stop.requested or last:
            if self._consumed >= trainer.num_training_batches and not last:
                # Lightning restores a save made on an epoch's last batch as "next epoch, all
                # batches done" and runs that epoch empty. Save once the epoch has closed instead,
                # the point Lightning's own ModelCheckpoint uses.
                self._save_at_epoch_end = True
            else:
                trainer.save_checkpoint(f"step-{step}.ckpt")
        if self.stop.requested:
            trainer.should_stop = True

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        # Lightning passes epoch_progress.processed to set_epoch, which counts the replayed epoch
        # end twice after a restart on an epoch end. current_epoch is right in both cases. This
        # hook runs after Lightning's call and before the epoch's iterator is created; it is
        # skipped on mid-epoch restarts, where Lightning's value is right and the pending
        # position must be kept.
        sampler = getattr(trainer.datamodule, "train_sampler", None)
        if sampler is not None:
            sampler.set_epoch(trainer.current_epoch)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self._save_at_epoch_end:
            self._save_at_epoch_end = False
            trainer.save_checkpoint(f"step-{trainer.global_step}.ckpt")


def write_status(run_dir: str, **fields) -> None:
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / ".status.json.tmp"
    tmp.write_text(json.dumps(fields | {"time": time.time()}))
    os.replace(tmp, path / "status.json")
