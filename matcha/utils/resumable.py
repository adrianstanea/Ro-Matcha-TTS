"""Exact-resume support for Lightning training (dissertation repo: docs/ROUND1.md, ADR 0013).

- ``StoreCheckpointIO`` routes every Lightning save through ``ro_tts_train.CheckpointStore``:
  atomic publish, checksums, a manifest with two verified generations, fallback, and
  ``weights_only=True`` loading. OmegaConf containers are converted to plain types first.
- ``ResumeCallback`` saves every ``save_every_n_steps`` optimizer steps and on SIGTERM/SIGINT.
  It records the number of batches actually *consumed* in the epoch (the sampler and workers
  run ahead of the loop), every RNG state and the run identity. Validation, including the
  sanity check and Matcha's epoch-end synthesis, can't move the training RNG: the RNG state is
  snapshotted when validation starts and restored at the next training batch.
- ``latest_checkpoint`` returns the newest verified checkpoint path for ``trainer.fit``.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch import Callback
from lightning.pytorch.plugins.io import CheckpointIO
from omegaconf import DictConfig, ListConfig, OmegaConf

from ro_tts_train import CheckpointStore, GracefulStop, capture_rng, check_identity, restore_rng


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
    def __init__(self, save_every_n_steps: int = 5000, stop_after_step: int = 0, metrics_file: str | None = None):
        self.save_every = save_every_n_steps
        self.stop_after = stop_after_step
        self.metrics_file = metrics_file
        self.identity: dict | None = None
        self.stop = GracefulStop()
        self._epoch: int | None = None
        self._consumed = 0
        self._resume_pos: dict | None = None
        self._pending_rng: dict | None = None

    # --- state -----------------------------------------------------------------------------
    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        checkpoint["ro_tts"] = {"rng": capture_rng(), "identity": self.identity,
                                "sampler": {"epoch": trainer.current_epoch, "consumed": self._consumed}}

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        state = checkpoint["ro_tts"]
        if self.identity is not None:
            check_identity(state["identity"], self.identity)
        self._resume_pos = state["sampler"]
        self._pending_rng = state["rng"]
        # read by TextMelDataModule.train_dataloader(), which Lightning calls after this hook
        trainer.datamodule.train_sampler_position = dict(state["sampler"])

    # --- RNG isolation of validation --------------------------------------------------------
    def on_sanity_check_start(self, trainer, pl_module) -> None:
        if self._pending_rng is None:
            self._pending_rng = capture_rng()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        if self._pending_rng is not None:
            restore_rng(self._pending_rng)
            self._pending_rng = None

    # --- progress, saving and stopping ------------------------------------------------------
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
                fh.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss)}) + "\n")
        if self.stop_after and step == self.stop_after:
            self.stop.requested = True
        last = trainer.max_steps > 0 and step >= trainer.max_steps
        if step % self.save_every == 0 or self.stop.requested or last:
            trainer.save_checkpoint(f"step-{step}.ckpt")
        if self.stop.requested:
            trainer.should_stop = True

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        if self._pending_rng is None:
            self._pending_rng = capture_rng()


def write_status(run_dir: str, **fields) -> None:
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / ".status.json.tmp"
    tmp.write_text(json.dumps(fields | {"time": time.time()}))
    os.replace(tmp, path / "status.json")
