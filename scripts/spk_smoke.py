"""SPK gates P0-P5 (part 2): the 1,000-step finite smoke of round3_spk_enc or round3_spk_fused, with the P4 records
(docs/collab/contract/SPK-brief.md §6: "a 1,000-step finite smoke, P4: step time against R1-spk's, and ``spk/norm``
over the smoke"), on the V100; modelled on scripts/m1_smoke.py.

    python scripts/spk_smoke.py --arm round3_spk_enc --out /store/runs/<dir> --cache <MANIFEST.json> --sha256 <hex> \\
        --cache-mlflow-run <run id> [--provisional-cache] [--steps 1000] [--baseline-steps N] [--seed 1] [overrides]

Trains the arm at its own settings (train_engine.yaml: fp16 AMP + GradScaler, eager, deterministic, batch 16, the
Round 1 SWARA manifests, 16 speakers) on the E cache ``--cache`` (its MANIFEST.json, opened read-only; its sha256 must
be ``--sha256`` before anything runs) for ``--steps`` steps, logging every step and validating every 500 (every
``--steps`` when that is fewer) on the Round 1 validation split (losses only), in ``<out>/run``. The MLflow experiment
is ``smoke-matcha``, as scripts/m1_smoke.py; ``engine.experiment=null`` among the overrides runs everything untracked
(and the training processes then get no ``MLFLOW_TRACKING_URI``). Then, in the same process (so on the same GPU and in
the same container), the P4 baseline: R1-spk (``experiment=round1_spk``, the same seed and overrides, no E cache) for
``--baseline-steps`` steps (default: ``--steps``, so both step times come from the same window), tracked exactly when
the arm is (both then log every step to the same MLflow server, so the step-time ratio carries no logging bias), in
``<out>/baseline_round1_spk``. Nothing is synthesised, and no RoTTS-Eval/Dev data or feature is read: every ``data.*``
and ``hydra.*`` override is refused (``RESERVED``), so both runs read the manifests their experiment composes, and the
verdict checks that these are the Round 1 SWARA train and val manifests of ``configs/data/swara_round1.yaml`` (REVIEW
collab/review d8d3008 low (2): a substring match on "rotts" missed a renamed path); nothing is written into the E
cache.

The verdict (one JSON line, also written to ``<out>/spk_smoke.json``, for a failed run too) is PASS only if:

- the generic checks of scripts/m1_smoke.py: the arm's run exited 0 and finished at ``--steps``, one training row per
  step, the validations at their steps, every validation value finite; training rows with a non-finite value are
  GradScaler skips (fp16 overflow), listed, at most ``MAX_SKIPPED`` of the steps; the final AMP scale is at least
  ``MIN_AMP_SCALE`` (fp16 only); every tensor of the final checkpoint's model and optimizer state is finite;
- SPK's own: every training row carries ``dur_loss``, ``prior_loss``, ``diff_loss``, ``spk/xref_digest`` and
  ``spk/norm`` (C: and ``spk/res_norm``), the ``spk/*`` values finite on every row (skipped steps included: they are
  forward values), and the x_ref digests of the steps all distinct (a new draw every step); against the init rebuilt
  here from the run's resolved config as the engine builds it (the SPK set-up from the same cache, ``set_seed`` of the
  init seed, then the adapter): ``spk_proj.weight`` moved, ``spk_emb.weight`` did not (built and unused: no gradient,
  Adam without weight decay), the buffer ``spk_ref_table`` is the init's bitwise, and C's ``spk_res`` moved;
- the P4 records were taken: the baseline run exited 0 and finished at ``--baseline-steps``, and both step times exist;
- data: the ``train_filelist_path`` and ``valid_filelist_path`` in both runs' ``config.json`` are the Round 1 ones
  (``configs/data/swara_round1.yaml``);
- when tracked: the arm's MLflow run (from ``<out>/run/run.json``) got the tags and metrics below.

Reported, not pass/fail:

- the GradScaler flag (THESIS, research/35 §5.4, for the full runs; recorded here too): skipped steps over 1 % of
  ``--steps``, or a final AMP scale below 128 (fp16), sets ``grad_scaler_flag`` with the reasons;
- P4: ``s_per_step`` (the arm's steady-state step time, over the second half of the run, as scripts/s5_smoke.py) and
  the baseline's, their ratio; the peak CUDA memory each training process printed (None on the CPU), and the largest
  resident set of the child processes (``ru_maxrss``);
- ``spk/norm`` (and C's ``spk/res_norm``) over the smoke: quantiles (min, 10 %, 50 %, 90 %, max), the mean, and the
  means over the first and last 100 steps.

MLflow (tracked runs; the arm's run in ``smoke-matcha``): tags ``ro_tts.engineering_only=true``, the run note
(``mlflow.note.content``) "Engineering only; not analysed (A12 e). ...", ``ro_tts.spk_emb_cache_dir`` (the cache
directory's name), ``ro_tts.spk_emb_manifest_sha256``, ``ro_tts.spk_emb_mlflow_run`` (the cache's own MLflow run),
``ro_tts.provisional_cache`` (true with ``--provisional-cache``), ``ro_tts.pgate``, ``ro_tts.smoke_verdict``,
``ro_tts.grad_scaler_flag`` and ``ro_tts.p4_baseline`` (how the baseline was measured); the ``smoke/*`` summary
metrics; and the verdict JSON as the artifact ``spk_smoke.json`` (best effort: a failed upload is recorded, not a
failure); ``ro_tts.p4_baseline_run`` names the baseline's own run (same experiment), which gets
``ro_tts.engineering_only=true``, its own note (``BASELINE_NOTE``), ``ro_tts.pgate=spk-p0-p5-smoke-p4-baseline`` and
``ro_tts.p4_baseline_of`` (the arm's run). The engine itself logs every training row (``spk/norm`` included) to both.

The global RNG of this process is forked around the rebuild. Paths are resolved before the runs (the engine runs from
the fork directory). An ``--out`` that is not empty is refused, so an old run is never resumed instead of rerun; so are
overrides of the settings the checks rely on (``RESERVED``): pass ``--arm``/``--seed``/``--steps``/``--cache``.
"""

import argparse
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_smoke import finite_tensors, last_checkpoint, read_rows, steady_s_per_step  # noqa: E402

ARMS = {"round3_spk_enc": "enc", "round3_spk_fused": "fused", "round3_spk_enc_cam": "enc"}  # _cam: the fallback
BASELINE_ARM = "round1_spk"
EXPERIMENT = "smoke-matcha"
UNTRACKED = "engine.experiment=null"
RESERVED = ("seed", "experiment", "engine.run_dir", "engine.max_steps", "engine.log_every", "engine.save_every",
            "engine.seed", "engine.stop_after_step", "engine.validation_every", "engine.experiment", "model.spk_enc",
            "data", "hydra", "run_root", "run_label")  # fmt: skip
# data: every data.* key (the manifests among them, so no RoTTS data); hydra: its config search path and groups
GROUPS = ("data", "model", "adapt", "engine")  # whole config groups: they would swap the data or the model
ROUND1_DATA = ROOT / "configs" / "data" / "swara_round1.yaml"  # the only manifests a smoke may train or validate on
MANIFEST_KEYS = ("train_filelist_path", "valid_filelist_path")
VALIDATE_EVERY = 500
MAX_SKIPPED = 0.05  # fraction of the steps the GradScaler may skip (pass/fail, as scripts/m1_smoke.py)
MIN_AMP_SCALE = 1.0
FLAG_SKIPPED = 0.01  # THESIS (research/35 §5.4): flag, do not fail, above 1 % skipped steps
FLAG_MIN_SCALE = 128.0  # ... or a final scale below 128
LOGGED = {
    "enc": ("dur_loss", "prior_loss", "diff_loss", "spk/xref_digest", "spk/norm"),
    "fused": ("dur_loss", "prior_loss", "diff_loss", "spk/xref_digest", "spk/norm", "spk/res_norm"),
}
PEAK_LINE = re.compile(r"\[matcha\.train_engine\] peak CUDA memory allocated ([0-9.]+) GiB")
QUANTILES = (0.0, 0.1, 0.5, 0.9, 1.0)
NOTE = (
    "Engineering only; not analysed (A12 e). SPK P0-P5 smoke of {arm} ({steps} steps, scripts/spk_smoke.py) on the E "
    "cache {cache} (manifest sha256 {sha}; provisional: {provisional}; research/35 §7.4)."
)
BASELINE_NOTE = (
    "Engineering only; not analysed (A12 e). P4 step-time baseline (round1_spk, {steps} steps, scripts/spk_smoke.py) "
    "for the SPK smoke of {arm}, MLflow run {run}."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:  # read-only
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_every(steps: int) -> int:
    return min(VALIDATE_EVERY, steps)


def train(experiment, run_dir, steps, seed, overrides, tracked, extra=()):
    """One training run in a subprocess; (exit code, the peak CUDA GiB the engine printed or None). Its output is
    passed through."""
    cmd = [
        sys.executable, "-m", "matcha.train_engine", f"experiment={experiment}", f"seed={seed}",
        f"engine.run_dir={run_dir}", f"engine.max_steps={steps}", "engine.log_every=1", f"engine.save_every={steps}",
        f"engine.validation_every={validate_every(steps)}", f"engine.experiment={EXPERIMENT if tracked else 'null'}",
        *extra, *overrides,
    ]  # fmt: skip
    env = dict(os.environ)
    if not tracked:
        env.pop("MLFLOW_TRACKING_URI", None)
    print("[spk_smoke]", " ".join(cmd), file=sys.stderr, flush=True)
    peak = None
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if m := PEAK_LINE.search(line):
                peak = float(m.group(1))
    return proc.returncode, peak


def run_config(run_dir):
    from matcha.engine_config import MatchaRunConfig

    return MatchaRunConfig.model_validate(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))


def init_state(c, state):
    """The model of run config ``c`` at init, as the engine builds it (the SPK set-up from the run's cache,
    ``set_seed`` of the init seed, then the adapter), on the CPU, the speaker map from ``state``; the global RNG is left
    as it was."""
    from accelerate.utils import set_seed
    from matcha.adapter import MatchaAdapter
    from matcha.train_engine import speaker_encoder

    from ro_tts_data.speakers import SpeakerMap

    speakers = SpeakerMap.from_checkpoint(state)
    with torch.random.fork_rng(devices=[]):
        spk = speaker_encoder(c, speakers)
        set_seed(c.engine_config().effective_init_seed)
        return MatchaAdapter(c, speakers=speakers, spk=spk).build_model().state_dict()


def _bad(r):
    return [k for k, v in r.items() if v is None or (isinstance(v, float) and not math.isfinite(v))]


def _quantiles(values):
    if not values:
        return None
    t = torch.tensor(values, dtype=torch.float64)
    return {f"q{int(q * 100)}": float(torch.quantile(t, q)) for q in QUANTILES} | {
        "mean": float(t.mean()),
        "first_100_mean": float(t[:100].mean()),
        "last_100_mean": float(t[-100:].mean()),
    }


def spk_checks(mode, train_rows, init, model):
    """SPK's own checks: (result fields, ok)."""
    missing = [r["step"] for r in train_rows if not set(LOGGED[mode]) <= set(r)]
    nonfinite = [
        (r["step"], k)
        for r in train_rows
        for k in LOGGED[mode]
        if k.startswith("spk/") and not (isinstance(r.get(k), (int, float)) and math.isfinite(r[k]))
    ]
    digests = [r.get("spk/xref_digest") for r in train_rows]
    moved = {k: not torch.equal(model[k], init[k]) for k in ("spk_proj.weight", "spk_emb.weight", "spk_ref_table")}
    if mode == "fused":
        moved["spk_res"] = not torch.equal(model["spk_res"], init["spk_res"])
    want = {"spk_proj.weight": True, "spk_emb.weight": False, "spk_ref_table": False} | (
        {"spk_res": True} if mode == "fused" else {}
    )
    result = {
        "rows_missing_keys": missing[:20],
        "spk_nonfinite": nonfinite[:20],
        "xref_digests_distinct": len(set(digests)) == len(digests),
        "moved_from_init": moved,
        "spk_logged": {
            k: _quantiles([r[k] for r in train_rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])])
            for k in LOGGED[mode]
            if k in ("spk/norm", "spk/res_norm")
        },
    }
    ok = not missing and not nonfinite and result["xref_digests_distinct"] and moved == want
    return result, ok


def run_checks(run_dir, arm, steps):
    """The generic checks of one finished (or failed) run: (result, ok, train rows, final state)."""
    from ro_tts_train import read_status

    rows = read_rows(run_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val/loss" in r]
    skipped = [r["step"] for r in train_rows if _bad(r)]  # fp16 overflow: the GradScaler skipped the step
    nonfinite = [(r.get("step"), k) for r in rows if "loss" not in r for k in _bad(r)]
    amp_scale = train_rows[-1].get("amp_scale") if train_rows else None
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    precision = cfg.get("engine", {}).get("mixed_precision")
    try:
        state_name = read_status(run_dir).state
    except (OSError, ValueError) as exc:
        state_name = f"unreadable: {exc}"
    step, state = last_checkpoint(run_dir)
    every = validate_every(steps)
    result = {
        "state": state_name,
        "final_step": step,
        "rows": len(rows),
        "steps_logged": [r["step"] for r in train_rows] == list(range(1, steps + 1)),
        "validations": [r["step"] for r in val_rows],
        "nonfinite_logged": nonfinite[:20],
        "grad_scaler_skipped_steps": skipped,
        "mixed_precision": precision,
        "final_amp_scale": amp_scale,
        "s_per_step": steady_s_per_step(train_rows, steps),
    }
    ok = (
        state_name == "finished"
        and step == steps
        and cfg.get("arm") == arm
        and result["steps_logged"]
        and result["validations"] == list(range(every, steps + 1, every))
        and not nonfinite
    )
    return result, ok, train_rows, state


def check(args, code, peak, base_code, base_peak):
    run_dir = args.out / "run"
    gen, ok, train_rows, state = run_checks(run_dir, args.arm, args.steps)
    skipped, scale, fp16 = gen["grad_scaler_skipped_steps"], gen["final_amp_scale"], gen["mixed_precision"] == "fp16"
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    result = {"arm": args.arm, "exit": code, **gen, "spk_enc": cfg.get("model", {}).get("spk_enc")}
    result["spk_emb"] = {
        "cache_dir": args.cache.parent.name,
        "manifest_sha256": args.sha256,
        "mlflow_run": args.cache_mlflow_run,
        "provisional": args.provisional_cache,
        "in_run_config": cfg.get("data", {}).get("spk_emb"),
    }
    ok = (
        ok
        and code == 0
        and len(skipped) <= MAX_SKIPPED * args.steps
        and (not fp16 or (scale is not None and scale >= MIN_AMP_SCALE))
        and result["spk_emb"]["in_run_config"] == {"cache": str(args.cache), "sha256": args.sha256}
    )
    reasons = []
    if len(skipped) > FLAG_SKIPPED * args.steps:
        reasons.append(f"{len(skipped)} skipped steps > 1 % of {args.steps}")
    if fp16 and (scale is None or scale < FLAG_MIN_SCALE):
        reasons.append(f"final AMP scale {scale} < {FLAG_MIN_SCALE:g}")
    result["grad_scaler_flag"] = {"flag": bool(reasons), "reasons": reasons, "rule": "THESIS research/35 §5.4"}
    if state is not None:
        n_model, bad_model = finite_tensors(state["model"])
        n_opt, bad_opt = finite_tensors(state["optimizer"])
        result |= {
            "model_tensors": n_model,
            "nonfinite_model": bad_model[:20],
            "optimizer_tensors": n_opt,
            "nonfinite_optimizer": bad_opt[:20],
        }
        try:
            spk, spk_ok = spk_checks(ARMS[args.arm], train_rows, init_state(run_config(run_dir), state), state["model"])
        except Exception as exc:  # a check that cannot be made fails the verdict, with the reason
            spk, spk_ok = {"spk_checks_error": f"{type(exc).__name__}: {exc}"}, False
        result |= spk
        ok = ok and not (bad_model or bad_opt) and spk_ok
    else:
        ok = False
    base, base_ok, _, _ = run_checks(args.out / "baseline_round1_spk", BASELINE_ARM, args.baseline_steps)
    ratio = (
        gen["s_per_step"] / base["s_per_step"]
        if gen["s_per_step"] is not None and base["s_per_step"] is not None
        else None
    )
    result["p4"] = {
        "s_per_step": gen["s_per_step"],
        "r1spk_s_per_step": base["s_per_step"],
        "s_per_step_ratio": ratio,
        "peak_cuda_gib_run": peak,
        "r1spk_peak_cuda_gib_run": base_peak,
        "peak_rss_kib_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "baseline": {"arm": BASELINE_ARM, "exit": base_code, "steps": args.baseline_steps, **base},
        "baseline_method": baseline_method(args),
    }
    ok = ok and base_ok and base_code == 0 and ratio is not None
    data = {"round1": round1_manifests(), "run": data_check(run_dir)}
    data["baseline"] = data_check(args.out / "baseline_round1_spk")
    result["data"] = data
    ok = ok and data["run"]["ok"] and data["baseline"]["ok"]
    result["last_row"] = {k: v for k, v in train_rows[-1].items() if k != "time"} if train_rows else None
    return result | {"verdict": "PASS" if ok else "FAIL"}


def round1_manifests() -> dict:
    """The Round 1 SWARA train and val manifests, as ``configs/data/swara_round1.yaml`` names them."""
    import yaml  # pylint: disable=import-outside-toplevel

    d = yaml.safe_load(ROUND1_DATA.read_text(encoding="utf-8"))
    return {k: d[k] for k in MANIFEST_KEYS}


def data_check(run_dir) -> dict:
    """The manifests a run trained and validated on (its ``config.json``); ``ok`` only when they are Round 1's."""
    cfg_path = run_dir / "config.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8")).get("data", {}) if cfg_path.exists() else {}
    got, want = {k: data.get(k) for k in MANIFEST_KEYS}, round1_manifests()
    return {"manifests": got, "ok": got == want}


def baseline_method(args) -> str:
    return (
        f"{BASELINE_ARM} seed {args.seed}, {args.baseline_steps} steps, same overrides, run by scripts/spk_smoke.py "
        "right after the arm in the same process and container (same GPU), tracked exactly as the arm (MLflow logging "
        "every step in both, or in neither); s/step over the second half of each run"
    )


def mlflow_record(args, result) -> dict:
    """Tags, summary metrics and the verdict artifact on the arm's MLflow run; returns what was written."""
    from mlflow.entities import Metric, RunTag
    from mlflow.tracking import MlflowClient

    info = json.loads((args.out / "run" / "run.json").read_text(encoding="utf-8"))
    run_id = info["mlflow_run_id"]
    base_id = json.loads((args.out / "baseline_round1_spk" / "run.json").read_text(encoding="utf-8"))["mlflow_run_id"]
    client = MlflowClient(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI") or info["tracking_uri"])
    tags = {
        "ro_tts.engineering_only": "true",
        "mlflow.note.content": NOTE.format(
            arm=args.arm,
            steps=args.steps,
            cache=args.cache.parent.name,
            sha=args.sha256,
            provisional=str(args.provisional_cache).lower(),
        ),
        "ro_tts.spk_emb_cache_dir": args.cache.parent.name,
        "ro_tts.spk_emb_manifest_sha256": args.sha256,
        "ro_tts.spk_emb_mlflow_run": args.cache_mlflow_run,
        "ro_tts.provisional_cache": str(args.provisional_cache).lower(),
        "ro_tts.pgate": "spk-p0-p5-smoke",
        "ro_tts.smoke_verdict": result["verdict"],
        "ro_tts.grad_scaler_flag": str(result["grad_scaler_flag"]["flag"]).lower(),
        "ro_tts.p4_baseline": baseline_method(args),
        "ro_tts.p4_baseline_run": base_id,
    }
    base_tags = {
        "ro_tts.engineering_only": "true",
        "mlflow.note.content": BASELINE_NOTE.format(steps=args.baseline_steps, arm=args.arm, run=run_id),
        "ro_tts.pgate": "spk-p0-p5-smoke-p4-baseline",
        "ro_tts.p4_baseline_of": run_id,
    }
    p4, logged = result["p4"], result.get("spk_logged") or {}
    values = {
        "smoke/s_per_step": p4["s_per_step"],
        "smoke/r1spk_s_per_step": p4["r1spk_s_per_step"],
        "smoke/s_per_step_ratio": p4["s_per_step_ratio"],
        "smoke/peak_cuda_gib": p4["peak_cuda_gib_run"],
        "smoke/r1spk_peak_cuda_gib": p4["r1spk_peak_cuda_gib_run"],
        "smoke/grad_scaler_skipped": len(result["grad_scaler_skipped_steps"]),
        "smoke/final_amp_scale": result["final_amp_scale"],
    }
    for key, q in logged.items():
        for stat in ("mean", "first_100_mean", "last_100_mean") if q else ():
            values[f"smoke/{key.replace('/', '_')}_{stat}"] = q[stat]
    now = int(__import__("time").time() * 1000)
    metrics = [Metric(k, float(v), now, 0) for k, v in values.items() if v is not None]
    client.log_batch(run_id, metrics=metrics, tags=[RunTag(k, v) for k, v in tags.items()])
    client.log_batch(base_id, tags=[RunTag(k, v) for k, v in base_tags.items()])
    written = {"run_id": run_id, "tags": sorted(tags), "metrics": sorted(m.key for m in metrics)}
    written["baseline"] = {"run_id": base_id, "tags": sorted(base_tags)}
    try:
        client.log_text(run_id, json.dumps(result, indent=1), "spk_smoke.json")
        written["artifact"] = "spk_smoke.json"
    except Exception as exc:  # best effort: the tags and metrics are the record
        written["artifact_error"] = f"{type(exc).__name__}: {exc}"
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--cache", type=Path, required=True, help="the E cache's MANIFEST.json (read only)")
    ap.add_argument("--sha256", required=True, help="the sha256 of that MANIFEST.json")
    ap.add_argument("--cache-mlflow-run", required=True, help="the MLflow run that recorded the cache")
    ap.add_argument("--provisional-cache", action="store_true", help="the cache is pending REVIEW (research/35 §7.4)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--baseline-steps", type=int, default=None, help="R1-spk's steps for P4 (default: --steps)")
    ap.add_argument("--seed", type=int, default=1)
    args, overrides = ap.parse_known_args()
    args.baseline_steps = args.steps if args.baseline_steps is None else args.baseline_steps
    if args.steps < 2 or args.baseline_steps < 2:
        sys.exit("--steps and --baseline-steps must be at least 2 (a step time needs two rows)")
    tracked = UNTRACKED not in overrides
    overrides = [o for o in overrides if o != UNTRACKED]
    keys = {o: o.lstrip("+~").split("=", 1)[0].replace("/", ".") for o in overrides}  # group/sub=... as group.sub
    reserved = [o for o, k in keys.items() if k in GROUPS or any(k == r or k.startswith(r + ".") for r in RESERVED)]
    if reserved:
        sys.exit(
            f"overrides {reserved} would change what the checks assume; use the flags ({UNTRACKED} alone is taken)"
        )
    if tracked and not os.environ.get("MLFLOW_TRACKING_URI"):
        sys.exit(f"MLFLOW_TRACKING_URI is unset: pass {UNTRACKED} to run untracked")
    if args.cache.name != "MANIFEST.json" or not args.cache.is_absolute():
        sys.exit(f"--cache must be the absolute path of a MANIFEST.json, got {args.cache}")
    got = sha256_file(args.cache)
    if got != args.sha256:
        sys.exit(f"{args.cache} has sha256 {got}, not --sha256 {args.sha256}")
    args.out = args.out.resolve()  # the engine runs from ROOT
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.out.mkdir(parents=True, exist_ok=True)
    spk_emb = [f"data.spk_emb.cache={args.cache}", f"data.spk_emb.sha256={args.sha256}"]
    code, peak = train(args.arm, args.out / "run", args.steps, args.seed, overrides, tracked, spk_emb)
    base = args.out / "baseline_round1_spk"
    base_code, base_peak = train(BASELINE_ARM, base, args.baseline_steps, args.seed, overrides, tracked)
    result = check(args, code, peak, base_code, base_peak)
    result["tracked"] = tracked
    if tracked:
        try:
            result["mlflow"] = mlflow_record(args, result)
        except Exception as exc:  # the record is part of the gate: a run without its tags fails
            result["mlflow"] = {"error": f"{type(exc).__name__}: {exc}"}
            result["verdict"] = "FAIL"
    (args.out / "spk_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
