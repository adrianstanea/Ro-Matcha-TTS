"""Matcha-TTS adapter for the shared accelerate training engine (``ro_tts_train.Engine``, ADR 0017).

The adapter reuses the LightningModule's own code so the engine path computes exactly what the verified
Lightning path computed (porting gate: tests/test_engine_port.py):

- the model is built by Hydra from the validated model config, as ``matcha/train.py`` does;
- the optimizer comes from ``MatchaTTS.configure_optimizers`` itself (Adam, no scheduler in the Round
  configs; a scheduler is refused because Lightning's epoch/step interval semantics aren't ported);
- the loss is ``sum(get_losses(batch).values())``, as ``BaseLightningClass.training_step`` returns it
  (duration + prior + flow-matching loss, unweighted; ``prior_loss=false`` makes that term 0);
- gradient clipping, fp16 AMP and its GradScaler, data order and per-step reseeding are the engine's
  (``clip_groups {"": 5.0}`` = Lightning's ``gradient_clip_val=5.0`` global norm).

R1-spk (``n_spks > 1``, ADR 0019 D2): Matcha's own ``spks = self.spk_emb(spks)`` path, unchanged. An
adaptation appends one embedding row, the mean of the base's trained rows, for the adaptation speaker
(research/collab/orch-a/10, "Adaptation protocol"); the speaker map is in the adapter state of every
checkpoint and in every export.

Validation is losses only (no synthesis). The same hook writes the weights-only exports that adaptation
runs keep at fixed steps (``export_steps``), because the engine's checkpoint store keeps only the newest
generations.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import hydra
import torch
from ro_tts_train import TrainAdapter, read_status
from ro_tts_train.identity import file_sha256

from matcha.engine_config import MatchaRunConfig
from matcha.speakers import SpeakerMap


def resolve_init(init_from: str) -> tuple[Path, str]:
    """(file, sha256) of a checkpoint file, or of a *finished* engine run dir's final checkpoint.

    A run that is still training (or was stopped) is refused: its newest checkpoint moves and rotates.
    """
    path = Path(init_from)
    manifest = path / "checkpoints" / "manifest.json"
    if path.is_dir():
        if not manifest.exists():
            raise FileNotFoundError(f"{path} is neither a checkpoint file nor a run dir with {manifest.name}")
        state = read_status(path).state if (path / "status.json").exists() else "unknown"
        if state != "finished":
            raise ValueError(f"base run {path} is {state}, not finished; pass a checkpoint file to use it anyway")
        generations = json.loads(manifest.read_text())["generations"]
        if not generations:
            raise FileNotFoundError(f"{manifest} lists no checkpoint")
        gen = generations[-1]
        path = manifest.parent / gen["file"]
        if file_sha256(path) != gen["sha256"]:
            raise ValueError(f"{path} fails its manifest checksum")
        return path, gen["sha256"]
    return path, file_sha256(path)


def base_speaker_map(path: Path) -> SpeakerMap | None:
    """The speaker map a base recorded: an engine checkpoint (adapter state) or an export; None if none."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    found = state.get("speaker_map") or (state.get("adapter") or {}).get("speaker_map")
    return SpeakerMap.model_validate(found) if found else None


def load_init_weights(model: torch.nn.Module, path: Path, speakers: SpeakerMap | None = None) -> None:
    """Weights only, from an engine checkpoint (``model``), a Lightning one (``state_dict``) or an export.
    With an adaptation speaker, the base's speaker embedding gets the mean of its trained rows appended."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = next((state[k] for k in ("model", "state_dict") if k in state), None)
    if weights is None:
        raise KeyError(f"{path} has no 'model' or 'state_dict' entry")
    if speakers is not None and speakers.adapt_speaker is not None:
        rows = weights["spk_emb.weight"]
        if rows.shape[0] != len(speakers.speakers):
            raise ValueError(f"base speaker embedding has {rows.shape[0]} rows, its map {len(speakers.speakers)}")
        weights = weights | {"spk_emb.weight": torch.cat([rows, rows.mean(0, keepdim=True)])}
    model.load_state_dict(weights)  # strict: a base from another arm (e.g. n_stress) must fail


def _publish(path: Path, obj: Any) -> None:
    """torch.save to a temporary file in the same directory, fsync, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class MatchaAdapter(TrainAdapter):
    def __init__(self, cfg: MatchaRunConfig, val_dataset=None, collate_fn=None, speakers: SpeakerMap | None = None):
        if (speakers is None) != (cfg.model.n_spks == 1):
            raise ValueError(f"n_spks={cfg.model.n_spks} needs {'no ' if cfg.model.n_spks == 1 else 'a '}speaker map")
        self.cfg, self.speakers = cfg, speakers
        self.init_path, self.init_sha256 = resolve_init(cfg.init_from) if cfg.init_from else (None, None)
        for stale in (Path(cfg.engine.run_dir) / "exports").glob(".*.tmp-*"):
            stale.unlink()  # left by a crash mid-export; never a finished export
        self.val_loader = None
        if val_dataset is not None:
            # as TextMelDataModule.val_dataloader, but in-process: a few batches don't pay for worker startup
            self.val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=cfg.data.batch_size,
                shuffle=False,
                drop_last=True,
                num_workers=0,
                collate_fn=collate_fn,
            )

    def build_model(self) -> torch.nn.Module:
        model_cfg = self.cfg.model.model_dump(by_alias=True)
        if self.speakers is not None:  # one embedding row per id (17 when adapting: the mean row)
            model_cfg["n_spks"] = self.speakers.n_rows
        model = hydra.utils.instantiate(model_cfg)
        if self.init_path is not None:
            load_init_weights(model, self.init_path, self.speakers)
        return model

    def configure_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        out = model.configure_optimizers()
        if "lr_scheduler" in out:
            raise NotImplementedError("Matcha's Lightning schedulers aren't ported to the engine path")
        return out["optimizer"]

    def state_dict(self) -> dict:
        """The speaker map, in every checkpoint (empty for the arms without speaker ids)."""
        return self.speakers.state() if self.speakers else {}

    def load_state_dict(self, state: dict) -> None:
        if state != self.state_dict():
            raise RuntimeError("speaker map changed since the checkpoint")

    def training_step(self, model: torch.nn.Module, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        losses = model.get_losses(batch)
        return sum(losses.values()), losses  # exactly BaseLightningClass.training_step's total

    def validate(self, model: torch.nn.Module, step: int) -> dict[str, float] | None:
        if step in self.cfg.export_steps:
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            _publish(
                Path(self.cfg.engine.run_dir) / "exports" / f"step-{step:09d}.pt",
                {"model": weights, "step": step} | self.state_dict(),
            )
        if self.val_loader is None:
            return None
        from accelerate.utils import send_to_device  # pylint: disable=import-outside-toplevel

        # Same flow-matching noise at every validation, so successive values are comparable. The engine
        # restores the training RNG afterwards.
        torch.manual_seed(self.cfg.seed)
        device = next(model.parameters()).device
        sums: dict[str, Any] = {}
        # No new compilation here, even when the training forwards are compiled: inference graphs compiled
        # by validation would join the compile cache, so a run resumed after a validation would pick different
        # kernels for later training steps than an uninterrupted run. (Training graphs guard on grad mode, so
        # under no_grad they don't match and these forwards run eagerly. torch.compiler.set_stance isn't in
        # NGC's 2.6.0a0.)
        with torch._dynamo.config.patch(disable=True):
            for batch in self.val_loader:
                losses = model.get_losses(send_to_device(batch, device))
                losses["loss"] = sum(losses.values())
                for k, v in losses.items():
                    sums[k] = sums.get(k, 0) + v.detach()  # stays on the device: no sync per batch
        n = len(self.val_loader)
        return {k: float(v) / n for k, v in sums.items()} if n else None
