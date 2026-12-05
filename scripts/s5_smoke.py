"""S5 gate P4 (part 2): the 1,000-step finite smoke of round2_s5 (docs/collab/contract/S5-G1-brief.md), on the V100.

    python scripts/s5_smoke.py --sidecar /store/stress/<sidecar>.jsonl --sha256 <hex> --out /store/runs/<dir> \
        [--steps 1000] [--seed 1] [hydra overrides]

Trains ``experiment=round2_s5`` at its own settings (train_engine.yaml: fp16 AMP + GradScaler, eager, deterministic,
batch 16, the Round 1 manifests, 16 speakers) on the given A4′ sidecar for ``--steps`` steps, logging every step and
validating every 500 (so the sidecar's validation rows are read too), in ``<out>/run``. The MLflow experiment is
``smoke-matcha`` (``engine.experiment=null`` among the overrides runs it untracked), so the smoke never lands in
round2-matcha. Then it checks, and prints one JSON verdict line:

- the run exited 0 and finished at ``--steps``, with one training row per step;
- every logged loss and validation value is finite (the engine logs a non-finite value as null); a non-finite
  ``grad_norm`` is a step the GradScaler skipped (fp16 overflow, the scale backs off), which is counted and reported
  but is not a failure;
- every tensor of the final checkpoint's model and optimizer state is finite;
- S5 trained: ``encoder.proj_w.conv_1_extra`` is nonzero and the DP stress embedding moved from its init
  (``dp_stress_seed(seed)``); which of its 4 rows moved is reported (row 2, secondary, moves only if the sidecar
  has secondary stress).

The sidecar's sha256 is checked here before the run starts (the engine checks it again). Nothing is written outside
``--out``; an ``--out`` that is not empty is refused, so an old run is never resumed instead of rerun.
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
        "engine.validation_every=500",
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


def check(args, code):
    from matcha.adapter import dp_stress_seed

    from ro_tts_train import read_status

    run_dir = args.out / "run"
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    nonfinite = [
        (r["step"], k)
        for r in rows
        for k, v in r.items()
        if (v is None or (isinstance(v, float) and not math.isfinite(v))) and not k.startswith("grad_norm")
    ]
    train_rows = [r for r in rows if "loss" in r]
    skipped = [r["step"] for r in train_rows if any(r[k] is None for k in r if k.startswith("grad_norm"))]
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    last = man["generations"][-1]
    state = torch.load(run_dir / "checkpoints" / last["file"], map_location="cpu", weights_only=True)
    n_model, bad_model = finite_tensors(state["model"])
    n_opt, bad_opt = finite_tensors(state["optimizer"])
    emb, extra = state["model"]["encoder.dp_stress_emb.weight"], state["model"]["encoder.proj_w.conv_1_extra"]
    init = torch.randn(*emb.shape, generator=torch.Generator().manual_seed(dp_stress_seed(args.seed)))
    moved = (emb != init).any(dim=1).tolist()
    elapsed = rows[-1]["elapsed"] if rows else None
    result = {
        "exit": code,
        "state": read_status(run_dir).state,
        "final_step": last["step"],
        "rows": len(rows),
        "steps_logged": [r["step"] for r in train_rows] == list(range(1, args.steps + 1)),
        "validations": [r["step"] for r in rows if "val/loss" in r],
        "nonfinite_logged": nonfinite[:20],
        "grad_scaler_skipped_steps": skipped,
        "final_amp_scale": train_rows[-1].get("amp_scale") if train_rows else None,
        "model_tensors": n_model,
        "nonfinite_model": bad_model[:20],
        "optimizer_tensors": n_opt,
        "nonfinite_optimizer": bad_opt[:20],
        "dp_extra_nonzero": bool(extra.any()),
        "dp_emb_rows_moved": moved,
        "last_row": {k: v for k, v in train_rows[-1].items() if k != "time"} if train_rows else None,
        "s_per_step": elapsed / args.steps if elapsed else None,
    }
    ok = (
        code == 0
        and result["state"] == "finished"
        and last["step"] == args.steps
        and result["steps_logged"]
        and result["validations"] == list(range(500, args.steps + 1, 500))
        and not (nonfinite or bad_model or bad_opt)
        and result["dp_extra_nonzero"]
        and moved[0]
        and moved[1]
    )
    return result | {"verdict": "PASS" if ok else "FAIL"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sidecar", type=Path, required=True, help="the A4′ stress-label sidecar (JSONL)")
    ap.add_argument("--sha256", required=True, help="its content sha256 (the run config pins it)")
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args, overrides = ap.parse_known_args()
    actual = hashlib.sha256(args.sidecar.read_bytes()).hexdigest()
    if actual != args.sha256:
        sys.exit(f"{args.sidecar}: sha256 {actual} != --sha256 {args.sha256}")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.out.mkdir(parents=True, exist_ok=True)
    code = run(args, overrides)
    if not (args.out / "run" / "metrics.jsonl").exists():
        print(json.dumps({"exit": code, "verdict": "FAIL", "error": "no metrics.jsonl"}))
        sys.exit(1)
    result = check(args, code)
    (args.out / "s5_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
