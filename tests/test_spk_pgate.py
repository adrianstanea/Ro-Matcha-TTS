"""SPK P-gate checklist (docs/collab/contract/SPK-brief.md §6 "P0-P5" and D0b "CUDA at P0", §3.5; modelled on
tests/test_m1_pgate.py of the M1 arm): what the CPU gates cannot settle. Each runs on the CPU now and is the V100 check
under ``MATCHA_TEST_DEVICE=cuda`` (the P-gate driver sets it; the default is cpu, as in tests/test_spk.py, so the two
files never run on different devices in one session). The data
is tests/test_spk.py's synthetic corpus and embedding cache (built under ``tmp_path``; no corpus audio, text or
embedding is read), and the builds are test_spk.py's (``set_seed``, then the adapter with the SPK set-up).

CRITERIA (fixed before these tests were run):

- **(i) D0b, the CUDA half.** Building round3_spk_enc or round3_spk_fused after ``set_seed`` leaves every CUDA
  generator exactly as building R1-spk does: on cuda, ``torch.cuda.get_rng_state_all()`` after the build is bitwise
  R1-spk's (and the CPU state too). On the CPU, where there is no CUDA RNG to read, the property is checked at its
  source by tests/test_spk.py::test_d0b_build_seeds_cuda_exactly_as_r1spk (the build makes exactly R1-spk's CUDA
  seeding calls), which is reused, not duplicated here: the P-gate driver runs it with the rest of test_spk.py's D0b.
- **(ii) The speaker path under autocast + GradScaler** (brief §3.5; kernel-numerics-verifier). Per arm, one train-mode
  ``MatchaAdapter.training_step`` (x_ref drawn at step 5, as base training does) of the full-size model under autocast
  (cuda: float16, as the V100 engine; CPU: bfloat16, the CPU's autocast dtype), the backward outside it through a
  GradScaler (``torch.amp.GradScaler(device)``), one optimizer step (Adam). Autocast is live in the encoder (some
  ``Conv1d`` of it gives the low-precision dtype). Every ``spk_proj`` call runs with autocast off on fp32 input and
  gives fp32; every ``_speaker_vector`` output is fp32 and bitwise the same call outside autocast; the logged
  ``spk/norm`` (and C's ``spk/res_norm``) is fp32 and finite. After unscaling, the gradients of ``spk_proj.weight``,
  ``spk_proj.bias`` (and C's ``spk_res``) are fp32 and finite, ``spk_emb`` gets none (or only zeros), and under C only
  the batch's speakers' ``spk_res`` rows are non-zero. After the step those parameters are fp32, finite and moved, and
  ``spk_emb`` and the buffer ``spk_ref_table`` are bitwise unchanged. GradScaler overflow at the 65536 init scale is
  handled as tests/test_m1_pgate.py does since c162781 (the ruling there): a step the scaler skips must leave every
  parameter bitwise unchanged and lower the scale, and the same batch is repeated; the assertions above are made on the
  first finite step, which must come within ``MAX_SCALER_SKIPS``.
- **(iii) The engine runs backward outside autocast, after begin_step** (``ro_tts_train.engine.Engine._train_step``:
  ``_reseed``, ``adapter.begin_step(self.step)``, ``with acc.autocast(): loss, logs = adapter.training_step(...)``, then
  ``acc.backward(loss)`` after the block). Per arm, 2 steps through ``build_engine`` in a subprocess (tiny dims, the
  synthetic corpus and cache), recording in order each ``begin_step`` (with its step), each ``training_step`` and each
  backward, with ``torch.is_autocast_enabled(device)`` for the last two. The sequence must be exactly
  ``begin_step(0), training_step (autocast on), backward (autocast off), begin_step(1), training_step (on), backward
  (off)``; the installed engine defines the hook itself (not emulated); every ``_speaker_vector`` output and the logged
  ``spk/norm`` (and C's ``spk/res_norm``) is fp32. On the CPU (``engine.mixed_precision=no``, a no-op autocast)
  ``Accelerator.autocast`` is replaced by CPU bfloat16 autocast.
- **A0-A3 on cuda** are tests/test_spk.py's ``test_a0_controls_match_bitwise`` and ``test_a1_a3_resume_matches_
  uninterrupted`` under ``MATCHA_TEST_DEVICE=cuda`` (fp16 AMP + GradScaler: their run_train drops the CPU's
  ``engine.mixed_precision=no`` there), which then also check that each run segment used one GPU and that the final
  GradScaler state exists and matches the last logged AMP scale.

    python tests/test_spk_pgate.py engine-autocast <out.json> [hydra overrides]   # (iii)'s subprocess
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

DEVICE = os.environ.get("MATCHA_TEST_DEVICE", "cpu")  # as tests/test_spk.py, whose A0-A3 the P-gate counts on
assert DEVICE in ("cpu", "cuda"), DEVICE
AMP_DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16
pytestmark = pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU")
BASE_ARM = "round1_spk"
MAX_SCALER_SKIPS = 16  # 65536 halved 16 times is 1: a scaler that still overflows there is a real fault
SPK_PARAMS = {"enc": ("spk_proj.weight", "spk_proj.bias"), "fused": ("spk_proj.weight", "spk_proj.bias", "spk_res")}
SPK_LOGGED = {"enc": ("spk/norm",), "fused": ("spk/norm", "spk/res_norm")}


def _spk():
    """tests/test_spk.py as a module (its corpus, builds and overrides); imported here so pytest does not collect its
    tests a second time under this file."""
    import test_spk

    return test_spk


ARMS = {"round3_spk_enc": "enc", "round3_spk_fused": "fused"}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return _spk().write_corpus(tmp_path_factory.mktemp("spk_pgate_corpus"))


def test_arms_are_test_spks():
    assert {a: m for a, (m, _) in _spk().SPK.items()} == ARMS


# === (i) D0b, the CUDA half ========================================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA RNG exists only with a GPU")
@pytest.mark.parametrize("arm", list(ARMS))
def test_i_cuda_rng_after_build_is_r1_spks(corpus, arm):
    torch.cuda.init()  # the generators exist before set_seed, so its seeding and any later one land at once
    states = {}
    for a in (arm, BASE_ARM):
        _, _, _, cpu, cuda = _spk().build(a, corpus)
        states[a] = (cpu, cuda)
    (cpu_spk, cuda_spk), (cpu_base, cuda_base) = states[arm], states[BASE_ARM]
    assert torch.equal(cpu_spk, cpu_base)
    assert cuda_spk and len(cuda_spk) == len(cuda_base) == torch.cuda.device_count()
    assert all(torch.equal(x, y) for x, y in zip(cuda_spk, cuda_base, strict=True))


# === (ii) the speaker path under autocast + GradScaler ============================================================


def _to(batch: dict) -> dict:
    return {k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@pytest.mark.parametrize("arm", list(ARMS))
def test_ii_speaker_path_under_autocast_and_grad_scaler(corpus, arm, monkeypatch):
    mode = ARMS[arm]
    if DEVICE == "cuda":  # restored after the test (monkeypatch)
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
        monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    _, ad, model, _, _ = _spk().build(arm, corpus)
    model = model.to(DEVICE).train()
    batch = _to(_spk().fixed_batch(corpus))
    ad.begin_step(5)
    seen = {"proj": [], "vector": [], "conv": []}
    vector = model._speaker_vector

    def recorded_vector(spks, spk_ref=None):
        out = vector(spks, spk_ref)
        seen["vector"].append((spks.clone(), None if spk_ref is None else spk_ref.detach().clone(), out.detach()))
        return out

    model._speaker_vector = recorded_vector
    hooks = [
        model.spk_proj.register_forward_hook(
            lambda m, args, out: seen["proj"].append((args[0].dtype, out.dtype, torch.is_autocast_enabled(DEVICE)))
        )
    ]
    hooks += [
        m.register_forward_hook(lambda m, args, out: seen["conv"].append(out.dtype))
        for m in model.encoder.modules()
        if isinstance(m, torch.nn.Conv1d)
    ]
    torch.manual_seed(5)
    with torch.autocast(DEVICE, dtype=AMP_DTYPE):
        assert torch.is_autocast_enabled(DEVICE)
        loss, logs = ad.training_step(model, batch)
    for h in hooks:
        h.remove()
    model._speaker_vector = vector
    assert AMP_DTYPE in seen["conv"], set(seen["conv"])  # autocast is live in the encoder
    # the model's call and the logged spk/norm's call (+ C's lookup of R rows is inside _speaker_vector)
    assert len(seen["proj"]) >= 2 and all(p == (torch.float32, torch.float32, False) for p in seen["proj"]), seen[
        "proj"
    ]
    assert len(seen["vector"]) >= 2
    for spks, ref, out in seen["vector"]:
        assert out.dtype == torch.float32
        with torch.no_grad():
            assert torch.equal(out, model._speaker_vector(spks, ref))  # the same values outside autocast
    for k in SPK_LOGGED[mode]:
        assert logs[k].dtype == torch.float32 and torch.isfinite(logs[k]), k
    assert ("spk/res_norm" in logs) == (mode == "fused")
    # backward outside autocast through a GradScaler, then one optimizer step, as the engine (accelerate) does; a step
    # the scaler skips (fp16 overflow at the 65536 init scale) is checked to be a skip and the batch repeated
    scaler = torch.amp.GradScaler(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    params = dict(model.named_parameters())
    spk = {k: params[k] for k in SPK_PARAMS[mode]}
    assert {k for k in params if k.startswith(("spk_proj.", "spk_res"))} == set(spk)
    table = model.spk_ref_table.detach().clone()
    for skips in range(MAX_SCALER_SKIPS + 1):
        if skips:
            with torch.autocast(DEVICE, dtype=AMP_DTYPE):
                loss, _ = ad.training_step(model, batch)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for name, p in spk.items():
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
    for name, p in spk.items():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    emb_grad = model.spk_emb.weight.grad
    assert emb_grad is None or not emb_grad.any()  # spk_emb is built and unused
    if mode == "fused":
        rows = sorted(set(batch["spks"].tolist()))
        nonzero = [i for i in range(model.spk_res.shape[0]) if model.spk_res.grad[i].any()]
        assert nonzero == rows, (nonzero, rows)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    scaler.step(optimizer)
    scaler.update()
    for name, p in spk.items():
        assert p.dtype == torch.float32 and torch.isfinite(p).all(), name
        assert not torch.equal(p, before[name]), f"the finite step did not move {name}"
    assert torch.equal(model.spk_emb.weight, before["spk_emb.weight"])
    assert torch.equal(model.spk_ref_table, table)


# === (iii) the engine: begin_step, then the forward under autocast, the backward outside it =======================


def engine_autocast(out: Path, overrides: list[str]) -> None:
    """(iii)'s subprocess: build the engine for ``overrides`` and train, recording in order each ``begin_step`` and,
    with whether autocast is on, each training step and each backward. On the CPU the engine's (no-op) autocast becomes
    CPU bfloat16 autocast."""
    import accelerate
    from hydra import compose, initialize_config_dir
    from matcha.adapter import MatchaAdapter
    from matcha.models.matcha_tts import MatchaTTS
    from matcha.train_engine import build_engine, load_config

    from ro_tts_train import TrainAdapter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    record = {"device": device, "events": [], "logged": [], "vector": [], "hook": "begin_step" in vars(TrainAdapter)}
    if device == "cpu":
        accelerate.Accelerator.autocast = lambda self, *a, **k: torch.autocast("cpu", dtype=torch.bfloat16)
    backward, training_step = accelerate.Accelerator.backward, MatchaAdapter.training_step
    begin_step, vector = MatchaAdapter.begin_step, MatchaTTS._speaker_vector

    def recorded_begin_step(self, step):
        record["events"].append(["begin_step", step])
        return begin_step(self, step)

    def recorded_backward(self, loss, **kwargs):
        record["events"].append(["backward", torch.is_autocast_enabled(device)])
        return backward(self, loss, **kwargs)

    def recorded_training_step(self, model, batch):
        record["events"].append(["training_step", torch.is_autocast_enabled(device)])
        loss, logs = training_step(self, model, batch)
        record["logged"].append(
            {k: str(v.dtype) for k, v in logs.items() if k.startswith("spk/") and k != "spk/xref_digest"}
        )
        return loss, logs

    def recorded_vector(self, spks, spk_ref=None):
        out = vector(self, spks, spk_ref)
        record["vector"].append(str(out.dtype))
        return out

    accelerate.Accelerator.backward, MatchaAdapter.training_step = recorded_backward, recorded_training_step
    MatchaAdapter.begin_step, MatchaTTS._speaker_vector = recorded_begin_step, recorded_vector
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = load_config(compose("train_engine.yaml", overrides=overrides))
    engine = build_engine(cfg)
    record["mixed_precision"] = cfg.engine.mixed_precision
    record["scaler"] = engine.accelerator.scaler is not None
    record["result"] = engine.fit()
    out.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("arm", list(ARMS))
def test_iii_engine_begin_step_then_backward_outside_autocast(corpus, tmp_path, arm):
    spk = _spk()
    hw = ["engine.mixed_precision=no"] if DEVICE == "cpu" else []
    overrides = [
        *spk.spk_overrides(arm, corpus), "data.batch_size=2", "data.num_workers=0", *spk.TINY, "engine.max_steps=2",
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
    assert record["hook"], "the installed ro_tts_train must define TrainAdapter.begin_step itself"
    assert record["events"] == [
        ["begin_step", 0], ["training_step", True], ["backward", False],
        ["begin_step", 1], ["training_step", True], ["backward", False],
    ]  # fmt: skip
    assert record["logged"] == [dict.fromkeys(SPK_LOGGED[ARMS[arm]], "torch.float32")] * 2
    assert len(record["vector"]) >= 4 and set(record["vector"]) == {"torch.float32"}


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "engine-autocast":
        engine_autocast(Path(sys.argv[2]), sys.argv[3:])
    else:
        sys.exit(__doc__)
