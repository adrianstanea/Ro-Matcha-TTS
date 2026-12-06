"""D1 P-gate checklist (THESIS-accepted, research/35 §4.1, collab/thesis 06dc82b; docs/collab/contract/D1-result.md
"Left for the V100 P-gates"): the three items the CPU gates could not settle. Each runs on the CPU now and is the V100
check under ``MATCHA_TEST_DEVICE=cuda`` (the P-gate driver sets it; with cuda present it is the default here too).

CRITERIA (fixed before these tests were run):

- **(i) D0b, the CUDA half.** Building the D1 model (round3_d1; round3_d1_s5) after ``set_seed`` leaves every CUDA
  generator exactly as building R1-spk (S5) does: on cuda, ``torch.cuda.get_rng_state_all()`` after the build is
  bitwise the base arm's (and the CPU state too, as tests/test_d1.py's D0b). On the CPU, where there is no CUDA RNG to
  read, the same property is checked at its source: the D1 head's build seeds no CUDA generator (no call reaches
  ``torch.cuda.manual_seed``/``manual_seed_all``, which a ``torch.manual_seed`` in place of
  ``torch.default_generator.manual_seed`` would make, and which ``fork_rng(devices=[])`` would not undo).
- **(ii) The head stays fp32 under autocast + GradScaler** (D1 brief §3.6; kernel-numerics-verifier). One train-mode
  forward of the whole round3_d1 model under autocast (cuda: float16, as the V100 engine; CPU: bfloat16, the CPU's
  autocast dtype), the backward outside it through a GradScaler (``torch.amp.GradScaler(device)``), one optimizer step:
  every input and the output of the head's estimator are float32 and the estimator runs with autocast off; ``dur_loss``
  is float32, and bitwise what the head's ``compute_loss`` gives outside autocast on the same inputs and RNG state;
  every head gradient (after unscaling) and every head parameter after the step is float32 and finite. Autocast
  would run the head's convolutions in the low precision on that device (checked), so the island is exercised.
- **(iii) The engine runs backward outside autocast** (read from ``ro_tts_train.engine.Engine._train_step`` in the
  umbrella at 4bbc64d: ``with acc.autocast(): loss, logs = adapter.training_step(...)``, then ``acc.backward(loss)``
  after the block). round3_d1 trains 2 steps through ``build_engine`` in a subprocess (tiny dims, the 4-row data of
  tests/test_backend.py) with ``Accelerator.backward`` and ``MatchaAdapter.training_step`` recording
  ``torch.is_autocast_enabled(device)`` when called: autocast is on in every training step and off in every backward.
  On cuda the engine's own fp16 autocast + GradScaler is used; on the CPU (where ``engine.mixed_precision`` is ``no``
  and the engine's autocast is a no-op) ``Accelerator.autocast`` is replaced by CPU bfloat16 autocast, so the test still
  checks where the engine opens and closes it.

    python tests/test_d1_pgate.py engine-autocast <out.json> [hydra overrides]   # (iii)'s subprocess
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
D1_ARMS = (("round3_d1", "round1_spk"), ("round3_d1_s5", "round2_s5"))


def _extra(arm):
    from _d1_probe import LABELS

    return [LABELS] if arm == "round3_d1_s5" else []  # the probe adds LABELS for round2_s5 itself


# === (i) D0b, the CUDA half ========================================================================================


@pytest.mark.parametrize("d1_arm", [d1 for d1, _ in D1_ARMS])
def test_i_head_build_touches_no_cuda_generator(d1_arm, monkeypatch):
    from _d1_probe import build

    calls, recorded = [], []
    for name in ("manual_seed", "manual_seed_all"):
        original = getattr(torch.cuda, name)
        monkeypatch.setattr(
            torch.cuda, name, lambda seed, _name=name, _f=original: (calls.append((_name, seed)), _f(seed))[1]
        )
    from matcha.models.components import duration_predictors

    original_build = duration_predictors.build_duration_fm

    def recorded_build(seed, **params):
        start = len(calls)
        head = original_build(seed, **params)
        recorded.append(calls[start:])
        return head

    monkeypatch.setattr("matcha.models.matcha_tts.build_duration_fm", recorded_build)
    _, model, _ = build(d1_arm, *_extra(d1_arm))
    assert model.dur_fm is not None and recorded == [[]], recorded  # the head's build: no CUDA seeding
    assert calls, "set_seed seeds the CUDA generators: the spy must see that call"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA RNG exists only with a GPU")
@pytest.mark.parametrize(("d1_arm", "base_arm"), D1_ARMS)
def test_i_cuda_rng_after_build_is_the_base_arms(d1_arm, base_arm):
    from _d1_probe import build

    torch.cuda.init()  # the generators exist before set_seed, so its seeding and any later one land at once
    states = {}
    for arm, extra in ((d1_arm, _extra(d1_arm)), (base_arm, [])):
        _, _, cpu = build(arm, *extra)
        states[arm] = (cpu, [s.clone() for s in torch.cuda.get_rng_state_all()])
    (cpu_d1, cuda_d1), (cpu_base, cuda_base) = states[d1_arm], states[base_arm]
    assert torch.equal(cpu_d1, cpu_base)
    assert cuda_d1 and len(cuda_d1) == len(cuda_base)
    assert all(torch.equal(x, y) for x, y in zip(cuda_d1, cuda_base, strict=True))


# === (ii) the head stays fp32 under autocast + GradScaler =========================================================


@pytest.mark.parametrize("arm", ["round3_d1", "round3_d1_s5"])
def test_ii_head_is_fp32_under_autocast_and_grad_scaler(arm):
    from _d1_probe import batch_for, build

    if DEVICE == "cuda":
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    _, model, _ = build(arm, *_extra(arm))
    model = model.to(DEVICE).train()
    b = {k: v.to(DEVICE) for k, v in batch_for("round2_s5" if "s5" in arm else "round1_spk").items()}
    seen = []

    def spy(module, args, out):
        # (x, mask, condition, t, extra): extra is None under D1 and S5's stress channels under D1+S5 (ruling B)
        seen.append(([a.dtype for a in args if a is not None], out.dtype, torch.is_autocast_enabled(DEVICE)))

    captured = {}
    original = model.dur_fm.compute_loss

    def capture(x1, enc_outputs, mask):
        captured.update(x1=x1.detach().clone(), cond=enc_outputs.detach().clone(), mask=mask.detach().clone())
        captured["rng"] = torch.get_rng_state() if DEVICE == "cpu" else torch.cuda.get_rng_state()
        return original(x1, enc_outputs, mask)

    model.dur_fm.compute_loss = capture
    hook = model.dur_fm.estimator.register_forward_hook(spy)
    torch.manual_seed(5)
    with torch.autocast(DEVICE, dtype=AMP_DTYPE):
        assert torch.is_autocast_enabled(DEVICE)
        dur, prior, diff, _ = model(**b)
    hook.remove()
    model.dur_fm.compute_loss = original
    # the island matters: on this device autocast runs the head's ops (conv1d) in the low precision
    with torch.autocast(DEVICE, dtype=AMP_DTYPE):
        probe = torch.nn.functional.conv1d(torch.ones(1, 2, 3, device=DEVICE), torch.ones(1, 2, 1, device=DEVICE))
    assert probe.dtype == AMP_DTYPE
    n_in = 5 if arm == "round3_d1_s5" else 4
    fp32_in = [torch.float32] * n_in
    assert seen and all(ins == fp32_in and out == torch.float32 and not on for ins, out, on in seen), seen
    assert dur.dtype == torch.float32
    # the fp32 island: the same loss outside autocast, from the same inputs and RNG state
    with torch.random.fork_rng(devices=[] if DEVICE == "cpu" else [torch.cuda.current_device()]):
        if DEVICE == "cpu":
            torch.set_rng_state(captured["rng"])
        else:
            torch.cuda.set_rng_state(captured["rng"])
        again = model.dur_fm.compute_loss(captured["x1"], captured["cond"], captured["mask"])
    assert torch.equal(dur.detach(), again.detach())
    # backward outside autocast through a GradScaler, as the engine (accelerate) does, then one step
    scaler = torch.amp.GradScaler(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler.scale(dur + prior + diff).backward()
    scaler.unscale_(optimizer)
    head = dict(model.dur_fm.named_parameters())
    for name, p in head.items():
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all(), name
    scaler.step(optimizer)
    scaler.update()
    for name, p in head.items():
        assert p.dtype == torch.float32 and torch.isfinite(p).all(), name


# === (iii) the engine runs backward outside autocast ==============================================================


def engine_autocast(out: Path, overrides: list[str]) -> None:
    """(iii)'s subprocess: build the engine for ``overrides`` and train, recording whether autocast is on in each
    training step and each backward. On the CPU the engine's (no-op) autocast becomes CPU bfloat16 autocast."""
    import accelerate
    from hydra import compose, initialize_config_dir

    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import build_engine, load_config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    record = {"device": device, "training_step": [], "backward": [], "dur_loss_dtype": []}
    if device == "cpu":
        accelerate.Accelerator.autocast = lambda self, *a, **k: torch.autocast("cpu", dtype=torch.bfloat16)
    backward, training_step = accelerate.Accelerator.backward, MatchaAdapter.training_step

    def recorded_backward(self, loss, **kwargs):
        record["backward"].append(torch.is_autocast_enabled(device))
        return backward(self, loss, **kwargs)

    def recorded_training_step(self, model, batch):
        record["training_step"].append(torch.is_autocast_enabled(device))
        loss, logs = training_step(self, model, batch)
        record["dur_loss_dtype"].append(str(logs["dur_loss"].dtype))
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
        "experiment=round3_d1", "seed=3", f"data.n_spks={N_SPK}", f"data.train_filelist_path={train}",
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
    assert record["dur_loss_dtype"] == ["torch.float32"] * 2  # the D1 head's loss: fp32 inside autocast


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "engine-autocast":
        engine_autocast(Path(sys.argv[2]), sys.argv[3:])
    else:
        sys.exit(__doc__)
