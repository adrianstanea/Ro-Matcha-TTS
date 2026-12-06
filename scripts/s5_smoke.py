"""S5 gate P4 (part 2): the 1,000-step finite smoke of round2_s5 (docs/collab/contract/S5-G1-brief.md), on the V100.

    python scripts/s5_smoke.py --sidecar /store/stress/<sidecar>.jsonl --sha256 <hex> --out /store/runs/<dir> \
        [--steps 1000] [--seed 1] [hydra overrides]

Trains ``experiment=round2_s5`` at its own settings (train_engine.yaml: fp16 AMP + GradScaler, eager, deterministic,
batch 16, the Round 1 manifests, 16 speakers) on the given A4′ sidecar for ``--steps`` steps, logging every step and
validating every 500 (so the sidecar's validation rows are read too), in ``<out>/run``. The MLflow experiment is
``smoke-matcha`` (``engine.experiment=null`` among the overrides runs it untracked), so the smoke never lands in
round2-matcha. Then it checks, and prints one JSON verdict line (also written to ``<out>/s5_smoke.json``, for a failed
run too):

- the run exited 0 and finished at ``--steps``, with one training row per step and validations at 500, 1000, ...;
- every validation value is finite (the engine logs a non-finite value as null). A training row with a non-finite
  value is an fp16 overflow step (the GradScaler skips it and backs off; the engine tolerates ``nonfinite_patience``
  of them in a row): such steps are listed and must be at most ``MAX_SKIPPED`` of the steps, and the final AMP scale
  at least ``MIN_AMP_SCALE`` (the precision is reported: an ``engine.mixed_precision=no`` override, e.g. a CPU dry
  run, has no scale to check, so the verdict JSON says which precision it is for);
- every tensor of the final checkpoint's model and optimizer state is finite;
- S5 trained: ``encoder.proj_w.conv_1_extra`` is nonzero and the DP stress embedding rows 0 (unstressed) and 1
  (primary) moved from their init (``dp_stress_seed(seed)``); all 4 rows' moves are reported (row 2, secondary, moves
  only if the sidecar has secondary stress; row 3 only if it has unknown words).

``s_per_step`` is the steady-state step time, from the second half of the run (after compile warm-up). The sidecar's
sha256 is checked here before the run starts (the engine checks it again). Paths are resolved before the run (the
engine runs from the fork directory). An ``--out`` that is not empty is refused, so an old run is never resumed
instead of rerun; so are overrides of the settings the checks rely on (``RESERVED``): pass ``--seed``/``--steps``.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESERVED = ("seed", "experiment", "engine.run_dir", "engine.max_steps", "engine.log_every", "engine.save_every",
            "engine.seed", "engine.stop_after_step", "engine.validation_every", "data.stress_labels")  # fmt: skip
VALIDATE_EVERY = 500
MAX_SKIPPED = 0.05  # fraction of the steps the GradScaler may skip
MIN_AMP_SCALE = 1.0


def run(args, overrides):
    cmd = [
        sys.executable,
        "-m",
        "matcha.train_engine",
        "experiment=round2_s5",
        f"seed={args.seed}",
        f"data.stress_labels={{sidecar:'{args.sidecar}',sha256:'{args.sha256}'}}",
        f"engine.run_dir={args.out / 'run'}",
        f"engine.max_steps={args.steps}",
        "engine.log_every=1",
        f"engine.save_every={args.steps}",
        f"engine.validation_every={VALIDATE_EVERY}",
        "engine.experiment=smoke-matcha",
        *overrides,
    ]
    print("[s5_smoke]", " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def finite_tensors(obj):
    """(number of tensors, names of the non-finite floating ones) in a nested state."""
    n, bad = 0, []

    def walk(x, name):
        nonlocal n
        if isinstance(x, torch.Tensor):
            n += 1
            if x.is_floating_point() and not torch.isfinite(x).all():
                bad.append(name)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{name}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{name}[{i}]")

    walk(obj, "")
    return n, bad


def read_rows(path):
    """The metrics rows; a truncated last line (a run killed mid-write) is dropped."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def last_checkpoint(run_dir):
    """(step, state) of the newest checkpoint, or (None, None) when the run saved none."""
    man = run_dir / "checkpoints" / "manifest.json"
    gens = json.loads(man.read_text())["generations"] if man.exists() else []
    if not gens:
        return None, None
    path = run_dir / "checkpoints" / gens[-1]["file"]
    return gens[-1]["step"], torch.load(path, map_location="cpu", weights_only=True)


def steady_s_per_step(train_rows, steps):
    """Seconds per step over the second half of the run (no compile warm-up)."""
    by_step = {r["step"]: r["elapsed"] for r in train_rows}
    a, b = steps // 2 + 1, steps
    return (by_step[b] - by_step[a]) / (b - a) if a < b and a in by_step and b in by_step else None


def check(args, code):
    from matcha.adapter import dp_stress_seed

    from ro_tts_train import read_status

    run_dir = args.out / "run"
    rows = read_rows(run_dir / "metrics.jsonl")

    def bad(r):
        return [k for k, v in r.items() if v is None or (isinstance(v, float) and not math.isfinite(v))]

    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val/loss" in r]
    skipped = [r["step"] for r in train_rows if bad(r)]  # fp16 overflow: the GradScaler skipped the step
    nonfinite = [(r.get("step"), k) for r in rows if "loss" not in r for k in bad(r)]
    amp_scale = train_rows[-1].get("amp_scale") if train_rows else None
    cfg_path = run_dir / "config.json"
    precision = json.loads(cfg_path.read_text())["engine"]["mixed_precision"] if cfg_path.exists() else None
    try:
        state_name = read_status(run_dir).state
    except (OSError, ValueError) as exc:
        state_name = f"unreadable: {exc}"
    step, state = last_checkpoint(run_dir)
    result = {
        "exit": code,
        "state": state_name,
        "final_step": step,
        "rows": len(rows),
        "steps_logged": [r["step"] for r in train_rows] == list(range(1, args.steps + 1)),
        "validations": [r["step"] for r in val_rows],
        "nonfinite_logged": nonfinite[:20],
        "grad_scaler_skipped_steps": skipped,
        "mixed_precision": precision,
        "final_amp_scale": amp_scale,
        "s_per_step": steady_s_per_step(train_rows, args.steps),
    }
    ok = (
        code == 0
        and state_name == "finished"
        and step == args.steps
        and result["steps_logged"]
        and result["validations"] == list(range(VALIDATE_EVERY, args.steps + 1, VALIDATE_EVERY))
        and not nonfinite
        and len(skipped) <= MAX_SKIPPED * args.steps
        and (precision != "fp16" or (amp_scale is not None and amp_scale >= MIN_AMP_SCALE))
    )
    if state is not None:
        n_model, bad_model = finite_tensors(state["model"])
        n_opt, bad_opt = finite_tensors(state["optimizer"])
        emb, extra = state["model"]["encoder.dp_stress_emb.weight"], state["model"]["encoder.proj_w.conv_1_extra"]
        init = torch.randn(*emb.shape, generator=torch.Generator().manual_seed(dp_stress_seed(args.seed)))
        moved = (emb != init).any(dim=1).tolist()
        result |= {
            "model_tensors": n_model,
            "nonfinite_model": bad_model[:20],
            "optimizer_tensors": n_opt,
            "nonfinite_optimizer": bad_opt[:20],
            "dp_extra_nonzero": bool(extra.any()),
            "dp_emb_rows_moved": moved,
        }
        ok = ok and not (bad_model or bad_opt) and result["dp_extra_nonzero"] and moved[0] and moved[1]
    else:
        ok = False
    result["last_row"] = {k: v for k, v in train_rows[-1].items() if k != "time"} if train_rows else None
    return result | {"verdict": "PASS" if ok else "FAIL"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sidecar", type=Path, required=True, help="the A4′ stress-label sidecar (JSONL)")
    ap.add_argument("--sha256", required=True, help="its content sha256 (the run config pins it)")
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args, overrides = ap.parse_known_args()
    args.sidecar, args.out = args.sidecar.resolve(), args.out.resolve()  # the engine runs from ROOT
    reserved = [o for o in overrides if o.lstrip("+~").split("=", 1)[0] in RESERVED]
    if reserved:
        sys.exit(f"overrides {reserved} would change what the checks assume; use --seed/--steps/--sidecar/--out")
    actual = hashlib.sha256(args.sidecar.read_bytes()).hexdigest()
    if actual != args.sha256:
        sys.exit(f"{args.sidecar}: sha256 {actual} != --sha256 {args.sha256}")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.out.mkdir(parents=True, exist_ok=True)
    result = check(args, run(args, overrides))
    (args.out / "s5_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
