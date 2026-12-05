"""Recording side of the porting gate (tests/test_engine_port.py).

The Lightning callback and the engine adapter attach the same ``Recorder`` to the model and the raw
torch optimizer, so both paths are observed at the same points with the same mechanism:

- ``scale``: the GradScaler scale used for the step (None without AMP);
- ``losses``: total and per-term losses returned by the training step; ``filepaths``: the batch; ``spks``: the
  batch's speaker ids (speaker arms only);
- ``backward_grads``: each parameter's ``.grad`` right after backward accumulated it
  (``register_post_accumulate_grad_hook``; scaled by the GradScaler under AMP);
- ``step_grads``: every ``.grad`` when ``optimizer.step`` runs, i.e. after unscaling and clipping
  (absent when the GradScaler skipped the step);
- ``params_after``: every parameter after ``optimizer.step`` (absent when skipped).

Run as a script for the engine side: ``python tests/_gate_capture.py <out.pt> <init.pt> <hydra overrides...>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from lightning.pytorch import Callback


class Recorder:
    def __init__(self) -> None:
        self.steps: list[dict] = []
        self.natural_init: dict | None = None

    def attach(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
        for name, p in model.named_parameters():
            p.register_post_accumulate_grad_hook(self._on_grad(name))
        # Wrap step rather than using step pre-hooks: Lightning's fp32 path passes the training closure
        # (forward, backward, clipping) *into* optimizer.step, so a pre-hook would fire before the
        # gradients exist. Running the closure first, as Adam.step itself does, observes both paths
        # at the point where Adam reads the gradients.
        original = optimizer.step

        def step(*args, **kwargs):
            closure = kwargs.pop("closure", args[0] if args else None)
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            self._snapshot("step_grads", model, grads=True)
            original()
            self._snapshot("params_after", model)
            return loss

        optimizer.step = step

    def begin(self, scale: float | None) -> None:
        self.steps.append({"scale": scale, "backward_grads": {}})

    def losses(self, losses: dict, filepaths: list[str], spks: torch.Tensor | None = None) -> None:
        self.steps[-1]["losses"] = {k: v.detach().cpu().clone() for k, v in losses.items()}
        self.steps[-1]["filepaths"] = list(filepaths)
        if spks is not None:
            self.steps[-1]["spks"] = spks.detach().cpu().clone()

    def _on_grad(self, name: str):
        def hook(p: torch.Tensor) -> None:
            self.steps[-1]["backward_grads"][name] = p.grad.detach().cpu().clone()

        return hook

    def _snapshot(self, key: str, model: torch.nn.Module, grads: bool = False) -> None:
        self.steps[-1][key] = {
            n: (p.grad if grads else p).detach().cpu().clone()
            for n, p in model.named_parameters()
            if not grads or p.grad is not None
        }

    def save(self, path: str) -> None:
        torch.save({"steps": self.steps, "natural_init": self.natural_init}, path)


def _cpu_state(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class GateCallback(Callback):
    """Lightning side: injected with ``+callbacks.gate._target_=_gate_capture.GateCallback`` (tests/ on PYTHONPATH)."""

    def __init__(self, out: str, init_state: str) -> None:
        self.out, self.init_state, self.rec = out, init_state, Recorder()

    def on_fit_start(self, trainer, pl_module) -> None:  # after the strategy built the optimizer
        self.rec.natural_init = _cpu_state(pl_module)
        pl_module.load_state_dict(torch.load(self.init_state, weights_only=True))
        self.rec.attach(pl_module, trainer.optimizers[0])

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        scaler = getattr(trainer.precision_plugin, "scaler", None)
        self.rec.begin(scaler.get_scale() if scaler is not None else None)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self.rec.losses({"loss": outputs["loss"], **outputs["log"]}, batch["filepaths"], batch.get("spks"))

    def on_fit_end(self, trainer, pl_module) -> None:
        self.rec.save(self.out)


def run_engine(out: str, init_state: str, overrides: list[str]) -> None:
    """Engine side: the real ``build_engine`` with an adapter that records the same quantities."""
    from hydra import compose, initialize_config_dir
    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import build_engine, load_config

    rec = Recorder()

    class CaptureAdapter(MatchaAdapter):
        scaler = None

        def build_model(self):
            model = super().build_model()
            rec.natural_init = _cpu_state(model)
            model.load_state_dict(torch.load(init_state, weights_only=True))
            return model

        def configure_optimizer(self, model):
            optimizer = super().configure_optimizer(model)
            rec.attach(model, optimizer)
            return optimizer

        def training_step(self, model, batch):
            rec.begin(self.scaler.get_scale() if self.scaler is not None else None)
            loss, logs = super().training_step(model, batch)
            rec.losses({"loss": loss, **logs}, batch["filepaths"], batch.get("spks"))
            return loss, logs

    if "experiment=round2_s2" in overrides:
        # The Lightning reference takes espeak-ng's stress marks; S2 now trains on A4′ labels (research/26 A4, A15),
        # so the gate compares through the tests-only espeak_legacy hatch, which needs an untracked run. Both sides
        # build the 4-row stress table (configs/experiment/lightning/round2_s2.yaml: n_stress 4, as the engine arm).
        overrides = [*overrides, "+data.stress_labels_source=espeak_legacy", "engine.experiment=null"]
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base="1.3"):
        cfg = load_config(compose("train_engine.yaml", overrides=overrides))
    engine = build_engine(cfg, adapter_cls=CaptureAdapter)
    engine.adapter.scaler = engine.accelerator.scaler
    engine.fit()
    rec.save(out)


if __name__ == "__main__":
    run_engine(sys.argv[1], sys.argv[2], sys.argv[3:])
