"""M1 P-gate checklist (docs/collab/contract/M1-brief.md §3.3 and §6 D0b "CUDA at P0", modelled on
tests/test_d1_pgate.py of the D1 arm): what the CPU gates cannot settle. Each runs on the CPU now and is the V100 check
under ``MATCHA_TEST_DEVICE=cuda`` (the P-gate driver sets it; with cuda present it is the default here too).

CRITERIA (fixed before these tests were run):

- **(i) D0b, the CUDA half.** Building round3_m1 or round3_m1_abl after ``set_seed`` leaves every CUDA generator
  exactly as building R1-spk does: on cuda, ``torch.cuda.get_rng_state_all()`` after the build is bitwise R1-spk's
  (and the CPU state too, as tests/test_m1.py's D0b). On the CPU, where there is no CUDA RNG to read, the property is
  checked at its source: the heads' build (``build_sfm_heads``) seeds no CUDA generator (no call reaches
  ``torch.cuda.manual_seed``/``manual_seed_all``, which a ``torch.manual_seed`` in place of
  ``torch.default_generator.manual_seed`` would make, and which ``fork_rng(devices=[])`` would not undo).
- **(ii) The SFM island stays fp32 under autocast + GradScaler** (brief §3.3; kernel-numerics-verifier). One
  train-mode forward of the whole model under autocast (cuda: float16, as the V100 engine; CPU: bfloat16, the CPU's
  autocast dtype), the backward outside it through a GradScaler (``torch.amp.GradScaler(device)``), one optimizer
  step. Autocast runs ``proj_sfm``'s convolutions in the low precision on that device (checked on its output
  convolution ``proj_sfm.proj``), so t_hat and log sigma2_hat come from low-precision values.
  Both arms: ``forward_smooth``'s t_hat and log sigma2_hat are float32. M1: ``compute_loss_sfm``'s four losses and six
  statistics are float32; ``mu_loss``, ``t_loss``, ``sigma_loss`` and the statistics (all inside the island) are
  bitwise what ``compute_loss_sfm`` gives outside autocast on the same inputs and RNG state; the estimator (the
  decoder) runs with autocast on, on float32 inputs, as designed (``sfm_loss`` is its fp32 MSE). Every head gradient
  (``proj_mu``, ``proj_sfm``; after unscaling) and every head parameter after the step is float32 and finite;
  M1-abl's t_hat / log sigma2_hat rows of ``proj_sfm.proj`` get exactly zero gradient.
- **(iii) The engine runs backward outside autocast** (``ro_tts_train.engine.Engine._train_step``: ``with
  acc.autocast(): loss, logs = adapter.training_step(...)``, then ``acc.backward(loss)`` after the block), as
  tests/test_d1_pgate.py (iii): round3_m1 trains 2 steps through ``build_engine`` in a subprocess (tiny dims, the 4-row
  data of tests/test_backend.py), recording ``torch.is_autocast_enabled(device)`` in each training step and backward,
  and the dtypes of the SFM losses and statistics it returns. On the CPU (``engine.mixed_precision=no``, a no-op
  autocast) ``Accelerator.autocast`` is replaced by CPU bfloat16 autocast.

    python tests/test_m1_pgate.py engine-autocast <out.json> [hydra overrides]   # (iii)'s subprocess
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

DEVICE = os.environ.get("MATCHA_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
assert DEVICE in ("cpu", "cuda"), DEVICE
AMP_DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU")
M1_ARMS = {"round3_m1": "sfm", "round3_m1_abl": "abl"}
BASE_ARM = "round1_spk"
HEADS = ("encoder.proj_mu.", "encoder.proj_sfm.")
MAX_SCALER_SKIPS = 16  # 65536 halved 16 times is 1: a scaler that still overflows there is a real fault
ISLAND = ("mu_loss", "t_loss", "sigma_loss")  # wholly inside the fp32 island; sfm_loss goes through the estimator
SFM_LOGGED = ("sfm_loss", *ISLAND, "sfm/t_hat", "sfm/t_h", "sfm/sigma2_hat", "sfm/sigma2_h", "sfm/delta")


# === (i) D0b, the CUDA half ========================================================================================


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_i_head_build_touches_no_cuda_generator(arm, monkeypatch):
    from _m1_probe import build

    from matcha.models.components import text_encoder

    calls, recorded = [], []
    for name in ("manual_seed", "manual_seed_all"):
        original = getattr(torch.cuda, name)
        monkeypatch.setattr(
            torch.cuda, name, lambda seed, _name=name, _f=original: (calls.append((_name, seed)), _f(seed))[1]
        )
    original_build = text_encoder.build_sfm_heads

    def recorded_build(*args, **kwargs):
        start = len(calls)
        heads = original_build(*args, **kwargs)
        recorded.append(calls[start:])
        return heads

    monkeypatch.setattr(text_encoder, "build_sfm_heads", recorded_build)
    _, model, _ = build(arm)
    assert model.encoder.proj_sfm is not None and recorded == [[]], recorded  # the heads' build: no CUDA seeding
    assert calls, "set_seed seeds the CUDA generators: the spy must see that call"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA RNG exists only with a GPU")
@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_i_cuda_rng_after_build_is_r1_spks(arm):
    from _m1_probe import build

    torch.cuda.init()  # the generators exist before set_seed, so its seeding and any later one land at once
    states = {}
    for a in (arm, BASE_ARM):
        _, _, cpu = build(a)
        states[a] = (cpu, [s.clone() for s in torch.cuda.get_rng_state_all()])
    (cpu_m1, cuda_m1), (cpu_base, cuda_base) = states[arm], states[BASE_ARM]
    assert torch.equal(cpu_m1, cpu_base)
    assert cuda_m1 and len(cuda_m1) == len(cuda_base)
    assert all(torch.equal(x, y) for x, y in zip(cuda_m1, cuda_base, strict=True))


# === (ii) the SFM island stays fp32 under autocast + GradScaler ===================================================


def _rng_state():
    return torch.get_rng_state() if DEVICE == "cpu" else torch.cuda.get_rng_state()


@pytest.mark.parametrize("arm", list(M1_ARMS))
def test_ii_island_is_fp32_under_autocast_and_grad_scaler(arm):
    from _m1_probe import batch_for, build

    mode = M1_ARMS[arm]
    if DEVICE == "cuda":
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    _, model, _ = build(arm)
    model = model.to(DEVICE).train()
    b = {k: (v.to(DEVICE) if v is not None else None) for k, v in batch_for(BASE_ARM).items()} | {"durations": None}
    seen = {"smooth": [], "head": [], "estimator": []}
    smooth, captured = model.encoder.forward_smooth, {}

    def recorded_smooth(h, y_mask):
        out = smooth(h, y_mask)
        seen["smooth"].append([o.dtype for o in out[2:]])  # t_hat, log sigma2_hat
        return out

    model.encoder.forward_smooth = recorded_smooth
    hooks = [
        model.encoder.proj_sfm.proj.register_forward_hook(lambda m, args, out: seen["head"].append(out.dtype)),
        model.decoder.estimator.register_forward_hook(
            lambda m, args, out: seen["estimator"].append(
                ([a.dtype for a in args[:2] + args[3:4]], torch.is_autocast_enabled(DEVICE))
            )
        ),
    ]
    if mode == "sfm":
        original = model.decoder.compute_loss_sfm

        def capture(x1, mask, xp, tp, logsigma_p, spks=None, cond=None):
            captured.update(
                args=[v.detach().clone() for v in (x1, mask, xp, tp, logsigma_p)], spks=spks, rng=_rng_state()
            )
            return original(x1, mask, xp, tp, logsigma_p, spks=spks, cond=cond)

        model.decoder.compute_loss_sfm = capture
    torch.manual_seed(5)
    with torch.autocast(DEVICE, dtype=AMP_DTYPE):
        assert torch.is_autocast_enabled(DEVICE)
        losses, stats = model.get_losses_and_stats(b)
    for h in hooks:
        h.remove()
    model.encoder.forward_smooth = smooth
    assert seen["head"] and all(d == AMP_DTYPE for d in seen["head"]), seen["head"]  # the head's conv: low precision
    assert seen["smooth"] and all(d == [torch.float32] * 2 for d in seen["smooth"]), seen["smooth"]
    if mode == "sfm":
        model.decoder.compute_loss_sfm = original
        assert all(losses[k].dtype == torch.float32 for k in SFM_LOGGED if k in losses)
        assert stats and all(v.dtype == torch.float32 for v in stats.values()), stats
        # the estimator: under autocast, on the island's fp32 x_t, mask and t
        assert seen["estimator"] == [([torch.float32] * 3, True)], seen["estimator"]
        # the island: the same values outside autocast, from the same inputs and RNG state
        with torch.random.fork_rng(devices=[] if DEVICE == "cpu" else [torch.cuda.current_device()]):
            if DEVICE == "cpu":
                torch.set_rng_state(captured["rng"])
            else:
                torch.cuda.set_rng_state(captured["rng"])
            again_l, again_s = model.decoder.compute_loss_sfm(*captured["args"], spks=captured["spks"])
        for k in ISLAND:
            assert torch.equal(losses[k].detach(), again_l[k].detach()), k
        assert stats.keys() == again_s.keys() and all(torch.equal(stats[k], again_s[k]) for k in stats)
    # backward outside autocast through a GradScaler, then one optimizer step, as the engine (accelerate) does. At the
    # default init scale (65536) the first fp16 backwards can overflow; the scaler then skips the step and lowers the
    # scale, which is its job (the V100 smokes skipped steps 1, 2 and 4). Changed after the V100 P-gate run
    # (2026-12-07, GPU 6, 23c105d): the first version asserted finite grads on the first backward, and round3_m1's
    # log sigma2 row of proj_sfm.proj.weight overflowed there. Now each skipped step is checked to be a skip
    # (parameters bitwise unchanged, the scale lowered) and the same batch is repeated; the grads, the M1-abl rows and
    # the finite fp32 parameters are asserted on the first step taken, which must come within MAX_SCALER_SKIPS.
    scaler = torch.amp.GradScaler(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    heads = {k: p for k, p in model.named_parameters() if k.startswith(HEADS)}
    assert len(heads) == 12, sorted(heads)
    for skips in range(MAX_SCALER_SKIPS + 1):
        if skips:
            with torch.autocast(DEVICE, dtype=AMP_DTYPE):
                losses, _ = model.get_losses_and_stats(b)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(sum(losses.values())).backward()
        scaler.unscale_(optimizer)
        for name, p in heads.items():
            assert p.grad is not None and p.grad.dtype == torch.float32, name
        if all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            break
        before, scale = {k: p.detach().clone() for k, p in model.named_parameters()}, scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        assert all(torch.equal(p, before[k]) for k, p in model.named_parameters()), "a non-finite step was taken"
        assert scaler.get_scale() < scale
    else:
        pytest.fail(f"no finite GradScaler step in {MAX_SCALER_SKIPS + 1} tries")
    for name, p in heads.items():
        assert torch.isfinite(p.grad).all(), name
    rows = [model.encoder.proj_sfm.proj.weight.grad[:2], model.encoder.proj_sfm.proj.bias.grad[:2]]
    assert all(not r.any() for r in rows) == (mode == "abl")  # M1-abl: the t / sigma rows are computed, never read
    before = {k: p.detach().clone() for k, p in heads.items()}
    scaler.step(optimizer)
    scaler.update()
    for name, p in heads.items():
        assert p.dtype == torch.float32 and torch.isfinite(p).all(), name
    assert any(not torch.equal(p, before[k]) for k, p in heads.items()), "the finite step did not move the heads"


# === (iii) the engine runs backward outside autocast ==============================================================


def engine_autocast(out: Path, overrides: list[str]) -> None:
    """(iii)'s subprocess: build the engine for ``overrides`` and train, recording whether autocast is on in each
    training step and each backward. On the CPU the engine's (no-op) autocast becomes CPU bfloat16 autocast."""
    import accelerate
    from hydra import compose, initialize_config_dir

    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import build_engine, load_config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    record = {"device": device, "training_step": [], "backward": [], "dtypes": []}
    if device == "cpu":
        accelerate.Accelerator.autocast = lambda self, *a, **k: torch.autocast("cpu", dtype=torch.bfloat16)
    backward, training_step = accelerate.Accelerator.backward, MatchaAdapter.training_step

    def recorded_backward(self, loss, **kwargs):
        record["backward"].append(torch.is_autocast_enabled(device))
        return backward(self, loss, **kwargs)

    def recorded_training_step(self, model, batch):
        record["training_step"].append(torch.is_autocast_enabled(device))
        loss, logs = training_step(self, model, batch)
        record["dtypes"].append({k: str(logs[k].dtype) for k in SFM_LOGGED})
        return loss, logs

    accelerate.Accelerator.backward, MatchaAdapter.training_step = recorded_backward, recorded_training_step
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(compose("train_engine.yaml", overrides=overrides))
    engine = build_engine(cfg)
    record["mixed_precision"] = cfg.engine.mixed_precision
    record["scaler"] = engine.accelerator.scaler is not None
    record["result"] = engine.fit()
    out.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_iii_engine_backward_runs_outside_autocast(tmp_path):
    from test_backend import N_SPK, TINY, _write, train_rows

    train = tmp_path / "train.jsonl"
    _write(train, train_rows("round1_spk"))
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    overrides = [
        "experiment=round3_m1", "seed=3", f"data.n_spks={N_SPK}", f"data.train_filelist_path={train}",
        f"data.valid_filelist_path={train}", "data.batch_size=2", "data.num_workers=0", *TINY, "engine.max_steps=2",
        "engine.log_every=1", "engine.validation_every=0", f"run_root={tmp_path}", "run_label=run", "compile=false",
        "engine.experiment=null", *hw,
    ]  # fmt: skip
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    if DEVICE == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    out = tmp_path / "record.json"
    cmd = [sys.executable, str(Path(__file__).resolve()), "engine-autocast", str(out), *overrides]
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-6000:]
    record = json.loads(out.read_text())
    assert record["device"] == DEVICE and record["result"] == "finished"
    assert record["mixed_precision"] == ("fp16" if DEVICE == "cuda" else "no")
    assert record["scaler"] == (DEVICE == "cuda")
    assert record["training_step"] == [True, True]  # the forward and the losses under autocast
    assert record["backward"] == [False, False]  # the backward outside it
    assert record["dtypes"] == [dict.fromkeys(SFM_LOGGED, "torch.float32")] * 2  # the island's outputs: fp32


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "engine-autocast":
        engine_autocast(Path(sys.argv[2]), sys.argv[3:])
    else:
        sys.exit(__doc__)
