"""D1 gates P0-P5 (part 2): the 1,000-step finite smoke of round3_d1 or round3_d1_s5 (docs/collab/contract/D1-brief.md
§6, "as for S5"), on the V100.

    python scripts/d1_smoke.py --arm round3_d1 --out /store/runs/<dir> [--steps 1000] [--seed 1] [hydra overrides]
    python scripts/d1_smoke.py --arm round3_d1_s5 --sidecar /store/stress/<sidecar>.jsonl --sha256 <hex> \
        --out /store/runs/<dir> [--steps 1000] [--seed 1] [hydra overrides]

Trains the arm at its own settings (train_engine.yaml: fp16 AMP + GradScaler, eager, deterministic, batch 16, the
Round 1 SWARA manifests, 16 speakers; round3_d1_s5 on the given A4′ sidecar, which it needs and round3_d1 refuses) for
``--steps`` steps, logging every step and validating every 500 on the Round 1 validation split (losses only), in
``<out>/run``. The MLflow experiment is ``smoke-matcha`` (``engine.experiment=null`` among the overrides runs it
untracked), as scripts/s5_smoke.py. Nothing is synthesised, and no RoTTS-Eval/Dev data or feature is read: an
override naming RoTTS data is refused. Then it checks, and prints one JSON verdict line (also written to
``<out>/d1_smoke.json``, for a failed run too), the generic checks of scripts/s5_smoke.py:

- the run exited 0 and finished at ``--steps``, one training row per step, validations at 500, 1000, ...;
- every validation value is finite; training rows with a non-finite value are GradScaler skips (fp16 overflow),
  listed, at most ``MAX_SKIPPED`` of the steps; the final AMP scale is at least ``MIN_AMP_SCALE`` (fp16 only; the
  verdict says which precision it is for);
- every tensor of the final checkpoint's model and optimizer state is finite;

and D1's own:

- every logged ``dur_loss`` (the D1 head's CFM loss, fp32) is finite, skipped steps included;
- the head trained: every ``dur_fm.`` weight moved from its init, which is rebuilt here from the run's resolved config
  as the engine builds it (``set_seed`` of the init seed, then the adapter: ``d1_init_seed(seed)``);
- ``proj_w`` (built, never called under D1) did not move from its init;
- round3_d1_s5: S5's stress embedding rows 0 (unstressed) and 1 (primary) moved from their init
  (``dp_stress_seed(seed)``; the embedding trains from the D1 loss, research/35 §4.1), all 4 rows' moves reported,
  ``encoder.proj_w.conv_1_extra`` is still zero, and the head's own zero-initialised stress weights
  ``dur_fm.estimator.conv_1_extra`` (THESIS ruling B, research/35 §4.2) moved from zero.

``s_per_step`` is the steady-state step time, from the second half of the run. The sidecar's sha256 is checked here
before the run starts (the engine checks it again). Paths are resolved before the run (the engine runs from the fork
directory). An ``--out`` that is not empty is refused, so an old run is never resumed instead of rerun; so are
overrides of the settings the checks rely on (``RESERVED``): pass ``--arm``/``--seed``/``--steps``/``--sidecar``.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_smoke import finite_tensors, last_checkpoint, read_rows, steady_s_per_step  # noqa: E402

ARMS = ("round3_d1", "round3_d1_s5")
RESERVED = ("seed", "experiment", "engine.run_dir", "engine.max_steps", "engine.log_every", "engine.save_every",
            "engine.seed", "engine.stop_after_step", "engine.validation_every", "data.stress_labels",
            "model.duration_predictor")  # fmt: skip
VALIDATE_EVERY = 500
MAX_SKIPPED = 0.05  # fraction of the steps the GradScaler may skip
MIN_AMP_SCALE = 1.0
S5_EMB = "encoder.dp_stress_emb.weight"
S5_EXTRA = "encoder.proj_w.conv_1_extra"
HEAD_EXTRA = "dur_fm.estimator.conv_1_extra"  # D1+S5: the head's stress weights, zero at init (ruling B)


def run(args, overrides):
    labels = []
    if args.arm == "round3_d1_s5":
        labels = [f"data.stress_labels={{sidecar:'{args.sidecar}',sha256:'{args.sha256}'}}"]
    cmd = [
        sys.executable,
        "-m",
        "matcha.train_engine",
        f"experiment={args.arm}",
        f"seed={args.seed}",
        *labels,
        f"engine.run_dir={args.out / 'run'}",
        f"engine.max_steps={args.steps}",
        "engine.log_every=1",
        f"engine.save_every={args.steps}",
        f"engine.validation_every={VALIDATE_EVERY}",
        "engine.experiment=smoke-matcha",
        *overrides,
    ]
    print("[d1_smoke]", " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def init_state(run_dir, state):
    """The model's initial state_dict, rebuilt from the run's resolved config as the engine builds it."""
    from accelerate.utils import set_seed

    from matcha.adapter import MatchaAdapter
    from matcha.engine_config import MatchaRunConfig
    from ro_tts_data.speakers import SpeakerMap

    c = MatchaRunConfig.model_validate(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    with torch.random.fork_rng(devices=[]):
        set_seed(c.engine_config().effective_init_seed)
        return MatchaAdapter(c, speakers=SpeakerMap.from_checkpoint(state)).build_model().state_dict()


def d1_checks(args, run_dir, state):
    """D1's own checks on the final checkpoint: (result fields, ok)."""
    from matcha.adapter import dp_stress_seed

    model, init = state["model"], init_state(run_dir, state)
    head = [k for k in model if k.startswith("dur_fm.") and k.endswith(".weight")]
    proj_w = [k for k in model if k.startswith("encoder.proj_w.")]
    result = {
        "head_weights": len(head),
        "head_weights_not_moved": [k for k in head if torch.equal(model[k], init[k])],
        "proj_w_moved": [k for k in proj_w if not torch.equal(model[k], init[k])],
    }
    ok = bool(head) and bool(proj_w) and not result["head_weights_not_moved"] and not result["proj_w_moved"]
    if args.arm == "round3_d1_s5":
        emb = model[S5_EMB]
        emb_init = torch.randn(*emb.shape, generator=torch.Generator().manual_seed(dp_stress_seed(args.seed)))
        moved = (emb != emb_init).any(dim=1).tolist()
        result |= {
            "dp_emb_init_is_derived_seed": torch.equal(emb_init, init[S5_EMB]),  # the rebuilt init is S5's
            "dp_emb_rows_moved": moved,
            "dp_extra_still_zero": not bool(model[S5_EXTRA].any()),
            "head_extra_init_zero": not bool(init[HEAD_EXTRA].any()),
            "head_extra_moved": bool(model[HEAD_EXTRA].any()),
        }
        ok = ok and result["dp_emb_init_is_derived_seed"] and moved[0] and moved[1] and result["dp_extra_still_zero"]
        ok = ok and result["head_extra_init_zero"] and result["head_extra_moved"]
    return result, ok


def check(args, code):
    from ro_tts_train import read_status

    run_dir = args.out / "run"
    rows = read_rows(run_dir / "metrics.jsonl")

    def bad(r):
        return [k for k, v in r.items() if v is None or (isinstance(v, float) and not math.isfinite(v))]

    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val/loss" in r]
    skipped = [r["step"] for r in train_rows if bad(r)]  # fp16 overflow: the GradScaler skipped the step
    nonfinite = [(r.get("step"), k) for r in rows if "loss" not in r for k in bad(r)]
    dur_nonfinite = [r["step"] for r in train_rows if "dur_loss" in bad(r) or "dur_loss" not in r]
    amp_scale = train_rows[-1].get("amp_scale") if train_rows else None
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    precision = cfg.get("engine", {}).get("mixed_precision")
    try:
        state_name = read_status(run_dir).state
    except (OSError, ValueError) as exc:
        state_name = f"unreadable: {exc}"
    step, state = last_checkpoint(run_dir)
    result = {
        "arm": args.arm,
        "exit": code,
        "state": state_name,
        "final_step": step,
        "rows": len(rows),
        "steps_logged": [r["step"] for r in train_rows] == list(range(1, args.steps + 1)),
        "validations": [r["step"] for r in val_rows],
        "nonfinite_logged": nonfinite[:20],
        "grad_scaler_skipped_steps": skipped,
        "dur_loss_nonfinite_steps": dur_nonfinite[:20],
        "mixed_precision": precision,
        "final_amp_scale": amp_scale,
        "duration_predictor": cfg.get("model", {}).get("duration_predictor"),
        "s_per_step": steady_s_per_step(train_rows, args.steps),
    }
    ok = (
        code == 0
        and state_name == "finished"
        and step == args.steps
        and cfg.get("arm") == args.arm
        and result["steps_logged"]
        and result["validations"] == list(range(VALIDATE_EVERY, args.steps + 1, VALIDATE_EVERY))
        and not nonfinite
        and not dur_nonfinite
        and len(skipped) <= MAX_SKIPPED * args.steps
        and (precision != "fp16" or (amp_scale is not None and amp_scale >= MIN_AMP_SCALE))
    )
    if state is not None:
        n_model, bad_model = finite_tensors(state["model"])
        n_opt, bad_opt = finite_tensors(state["optimizer"])
        d1, d1_ok = d1_checks(args, run_dir, state)
        result |= {
            "model_tensors": n_model,
            "nonfinite_model": bad_model[:20],
            "optimizer_tensors": n_opt,
            "nonfinite_optimizer": bad_opt[:20],
            **d1,
        }
        ok = ok and not (bad_model or bad_opt) and d1_ok
    else:
        ok = False
    result["last_row"] = {k: v for k, v in train_rows[-1].items() if k != "time"} if train_rows else None
    return result | {"verdict": "PASS" if ok else "FAIL"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--sidecar", type=Path, help="round3_d1_s5 only: the A4′ stress-label sidecar (JSONL)")
    ap.add_argument("--sha256", help="round3_d1_s5 only: the sidecar's content sha256 (the run config pins it)")
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args, overrides = ap.parse_known_args()
    keys = {o: o.lstrip("+~").split("=", 1)[0] for o in overrides}
    reserved = [o for o, k in keys.items() if any(k == r or k.startswith(r + ".") for r in RESERVED)]
    if reserved:
        sys.exit(f"overrides {reserved} would change what the checks assume; use --arm/--seed/--steps/--sidecar/--out")
    rotts = [o for o in overrides if "rotts" in o.lower()]
    if rotts:
        sys.exit(f"overrides {rotts} name RoTTS data: the smoke trains and validates on the Round 1 SWARA splits only")
    if (args.sidecar is None) != (args.sha256 is None) or (args.sidecar is not None) != (args.arm == "round3_d1_s5"):
        sys.exit("--sidecar and --sha256 go together, and only with --arm round3_d1_s5 (which needs them)")
    args.out = args.out.resolve()  # the engine runs from ROOT
    if args.sidecar is not None:
        args.sidecar = args.sidecar.resolve()
        actual = hashlib.sha256(args.sidecar.read_bytes()).hexdigest()
        if actual != args.sha256:
            sys.exit(f"{args.sidecar}: sha256 {actual} != --sha256 {args.sha256}")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.out.mkdir(parents=True, exist_ok=True)
    result = check(args, run(args, overrides))
    (args.out / "d1_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
