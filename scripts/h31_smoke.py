"""H3.1 arm B1, the deferred P4 smoke (tests/test_h31_b1.py, research/32 §8): 1,000 finite steps of h31_b1 on the V100.

    python scripts/h31_smoke.py --features /store/features/h31/v2/bert-cased-L9-12 --cache-key <hex> \
        --zscore-stats <hex> --out /store/runs/<dir> [--steps 1000] [--seed 1] [hydra overrides]

Trains ``experiment=h31_b1`` at its own settings (train_engine.yaml: fp16 AMP + GradScaler, eager, deterministic,
batch 16, the Round 1 manifests, 16 speakers, feature dropout 0.1) on the feature cache in ``--features``
(``train.safetensors``, ``val.safetensors``, ``zscore_stats.safetensors``) for ``--steps`` steps, logging every step
and validating every 500, in ``<out>/run``. The MLflow experiment is ``smoke-matcha``, as scripts/s5_smoke.py.

Before the run: ``zscore_stats.safetensors`` must hash to ``--zscore-stats``; where the extractor's
``<split>.manifest.json`` is present, its ``cache_key``, ``zscore_stats`` and ``shard_sha256`` must match (the engine
checks every shard's cache key again). Then it checks, and prints one JSON verdict line (also written to
``<out>/h31_smoke.json``, for a failed run too), the generic checks of scripts/s5_smoke.py:

- the run exited 0 and finished at ``--steps``, one training row per step, validations at 500, 1000, ...;
- every validation value is finite; training rows with a non-finite value are GradScaler skips (fp16 overflow),
  listed, at most ``MAX_SKIPPED`` of the steps; the final AMP scale is recorded and at least ``MIN_AMP_SCALE``
  (fp16 only; the verdict says which precision it is for);
- every tensor of the final checkpoint's model and optimizer state is finite;

and B1's own: ``encoder.word_proj_mu`` (P_mu) and ``encoder.word_proj_dp`` (P_d), zero at init, both moved from zero
(their Frobenius norms are reported). An ``--out`` that is not empty is refused, and so are overrides of what the
checks rely on (``RESERVED``).
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_smoke import finite_tensors, last_checkpoint, read_rows, steady_s_per_step  # noqa: E402

RESERVED = ("seed", "experiment", "engine.run_dir", "engine.max_steps", "engine.log_every", "engine.save_every",
            "engine.seed", "engine.stop_after_step", "engine.validation_every", "data.word_features",
            "data.word_features.zscore_stats", "data.word_features.cache_key", "data.word_features.train_shard",
            "data.word_features.valid_shard")  # fmt: skip
VALIDATE_EVERY = 500
MAX_SKIPPED = 0.05  # fraction of the steps the GradScaler may skip
MIN_AMP_SCALE = 1.0
WORD_KEYS = ("encoder.word_proj_mu", "encoder.word_proj_dp")
SPLITS = {"train": "train.safetensors", "val": "val.safetensors"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check_cache(args):
    """Refuse a feature directory that is not the one the hashes name; returns what was checked."""
    stats = sha256(args.features / "zscore_stats.safetensors")
    if stats != args.zscore_stats:
        sys.exit(f"{args.features}/zscore_stats.safetensors: sha256 {stats} != --zscore-stats {args.zscore_stats}")
    checked = {"zscore_stats_sha256": stats}
    for split, shard in SPLITS.items():
        if not (args.features / shard).is_file():
            sys.exit(f"{args.features / shard}: missing")
        man = args.features / f"{split}.manifest.json"
        if not man.is_file():
            checked[split] = "no extractor manifest; the engine checks the shard's cache key"
            continue
        m = json.loads(man.read_text(encoding="utf-8"))
        actual = sha256(args.features / shard)
        want = {"cache_key": args.cache_key, "zscore_stats": args.zscore_stats, "shard_sha256": actual}
        got = {k: m.get(k) for k in want}
        if got != want:
            sys.exit(f"{man}: {got} != {want}")
        checked[split] = {"shard_sha256": actual, "source_manifest": m.get("source_manifest")}
    return checked


def run(args, overrides):
    cmd = [
        sys.executable,
        "-m",
        "matcha.train_engine",
        "experiment=h31_b1",
        f"seed={args.seed}",
        f"data.word_features.zscore_stats={args.zscore_stats}",
        f"data.word_features.cache_key={args.cache_key}",
        f"data.word_features.train_shard={args.features / SPLITS['train']}",
        f"data.word_features.valid_shard={args.features / SPLITS['val']}",
        f"engine.run_dir={args.out / 'run'}",
        f"engine.max_steps={args.steps}",
        "engine.log_every=1",
        f"engine.save_every={args.steps}",
        f"engine.validation_every={VALIDATE_EVERY}",
        "engine.experiment=smoke-matcha",
        *overrides,
    ]
    print("[h31_smoke]", " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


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
    amp_scale = train_rows[-1].get("amp_scale") if train_rows else None
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    precision = cfg["engine"]["mixed_precision"] if cfg else None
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
        "cache": args.cache_checked,
        "run_word_features": cfg["data"].get("word_features") if cfg else None,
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
        and cfg is not None
        and cfg["arm"] == "h31_b1"
        and (cfg["data"].get("word_features") or {}).get("cache_key") == args.cache_key
    )
    if state is not None:
        n_model, bad_model = finite_tensors(state["model"])
        n_opt, bad_opt = finite_tensors(state["optimizer"])
        norms = {k: float(state["model"][k].float().norm()) for k in WORD_KEYS}
        result |= {
            "model_tensors": n_model,
            "nonfinite_model": bad_model[:20],
            "optimizer_tensors": n_opt,
            "nonfinite_optimizer": bad_opt[:20],
            "word_proj_norms": norms,  # both 0 at init
            "word_proj_moved": {k: bool(state["model"][k].any()) for k in WORD_KEYS},
        }
        ok = ok and not (bad_model or bad_opt) and all(result["word_proj_moved"].values())
    else:
        ok = False
    result["last_row"] = {k: v for k, v in train_rows[-1].items() if k != "time"} if train_rows else None
    return result | {"verdict": "PASS" if ok else "FAIL"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", type=Path, required=True, help="the extractor's output directory (read only)")
    ap.add_argument("--cache-key", required=True, help="the shards' cache key (data.word_features.cache_key)")
    ap.add_argument("--zscore-stats", required=True, help="sha256 of zscore_stats.safetensors")
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args, overrides = ap.parse_known_args()
    args.features, args.out = args.features.resolve(), args.out.resolve()  # the engine runs from ROOT
    reserved = [o for o in overrides if o.lstrip("+~").split("=", 1)[0] in RESERVED]
    if reserved:
        sys.exit(f"overrides {reserved} would change what the checks assume; use the script's own options")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.cache_checked = check_cache(args)
    args.out.mkdir(parents=True, exist_ok=True)
    result = check(args, run(args, overrides))
    (args.out / "h31_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
