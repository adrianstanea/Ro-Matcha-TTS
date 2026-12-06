"""M1 gates P0-P5 (part 2): the 1,000-step finite smoke of round3_m1 or round3_m1_abl, with the P4 records
(docs/collab/contract/M1-brief.md §6: "a 1,000-step finite smoke, P4: step time and peak memory of the frame-rate
layer 6 on the longest SWARA batch, and the t_hat_h / Delta distribution over the smoke"), on the V100.

    python scripts/m1_smoke.py --arm round3_m1 --out /store/runs/<dir> [--steps 1000] [--seed 1] [hydra overrides]
    python scripts/m1_smoke.py --arm round3_m1_abl --out /store/runs/<dir> [--steps 1000] [--seed 1] [hydra overrides]

Trains the arm at its own settings (train_engine.yaml: fp16 AMP + GradScaler, eager, deterministic, batch 16, the
Round 1 SWARA manifests, 16 speakers) for ``--steps`` steps, logging every step and validating every 500 on the Round 1
validation split (losses only), in ``<out>/run``. The MLflow experiment is ``smoke-matcha`` (``engine.experiment=null``
among the overrides runs it untracked), as scripts/d1_smoke.py. Nothing is synthesised, and no RoTTS-Eval/Dev data or
feature is read: an override naming RoTTS data is refused. Then it checks, and prints one JSON verdict line (also
written to ``<out>/m1_smoke.json``, for a failed run too), the generic checks of scripts/s5_smoke.py:

- the run exited 0 and finished at ``--steps``, one training row per step, validations at 500, 1000, ...;
- every validation value is finite; training rows with a non-finite value are GradScaler skips (fp16 overflow),
  listed, at most ``MAX_SKIPPED`` of the steps; the final AMP scale is at least ``MIN_AMP_SCALE`` (fp16 only; the
  verdict says which precision it is for);
- every tensor of the final checkpoint's model and optimizer state is finite;

and M1's own:

- every training row carries the arm's losses (M1: ``sfm_loss``, ``coarse_loss``, ``mu_loss``, ``t_loss``,
  ``sigma_loss`` with ``dur_loss`` and ``prior_loss``; M1-abl: ``diff_loss``, ``coarse_loss``, ``dur_loss``,
  ``prior_loss``), and M1's rows its six ``sfm/*`` statistics (M1-abl's none), each finite on every row, skipped steps
  included (they are forward values);
- the heads trained: every ``encoder.proj_mu.`` and ``encoder.proj_sfm.`` weight moved from its init, which is rebuilt
  here from the run's resolved config as the engine builds it (``set_seed`` of the init seed, then the adapter:
  ``m1_init_seed(seed)``); the t_hat / log sigma2_hat rows (rows 0 and 1 of ``encoder.proj_sfm.proj``) moved under M1
  and did not under M1-abl (computed, never read: zero gradient, Adam without weight decay).

The P4 records (reported, not pass/fail, except that a failure to take them fails the verdict):

- ``s_per_step``: the steady-state step time, from the second half of the run;
- ``peak_cuda_gib_run``: the training process's peak CUDA memory allocated, as ``matcha.train_engine`` prints it
  (None on the CPU); ``peak_rss_kib_children``: the largest resident set of the child processes (``ru_maxrss``);
- ``p4``: one training forward and backward of the final model on the longest SWARA batch (the ``batch_size`` rows of
  the training manifest with the largest ``duration``), at the run's precision (fp16 autocast + a GradScaler, as the
  engine; fp32 when ``mixed_precision`` is ``no``): on cuda, the peak CUDA memory of the whole step, of
  ``forward_smooth`` (layer 6 at frame rate and the two heads) and of the frame-rate layer 6 alone (the encoder call
  over its last layer), each as the peak during the call minus the allocation at its start, and the memory each
  leaves allocated for the backward; the batch's mel frames. CPU: the step runs, the CUDA values are None;
- ``distribution``: (a) over the training rows, the quantiles (min, 10 %, 50 %, 90 %, max) and the means over the
  first and last 100 steps of the logged batch means ``sfm/t_hat``, ``sfm/t_h``, ``sfm/sigma2_hat``, ``sfm/sigma2_h``,
  ``sfm/delta`` and ``sfm/delta_gt_1``; (b) per item over the Round 1 validation split, with the final model in eval
  mode and fp32: the head's t_hat and sigma2_hat, the training projection's t_h and Delta (``compute_loss_sfm`` on
  the item alone, its estimator replaced by zeros: the statistics do not read it), and the head's inference sum
  ``sqrt(sigma2_hat) + (1 - sigma_min) t_hat`` (inference Delta = max(alpha * sum, 1)), as quantiles, the share of
  items whose training Delta is above 1, and whether the dev-mean t_hat is below 0.05 (research/35's "SFM effectively
  inactive" rule; on the validation split here, so a pointer, not the rule's dev-set reading). M1 only.

The global RNG of this process is forked around the rebuilds and the records. Paths are resolved before the run (the
engine runs from the fork directory). An ``--out`` that is not empty is refused, so an old run is never resumed
instead of rerun; so are overrides of the settings the checks rely on (``RESERVED``): pass ``--arm``/``--seed``/
``--steps``.
"""

import argparse
import contextlib
import json
import math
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

ARMS = {"round3_m1": "sfm", "round3_m1_abl": "abl"}
RESERVED = ("seed", "experiment", "engine.run_dir", "engine.max_steps", "engine.log_every", "engine.save_every",
            "engine.seed", "engine.stop_after_step", "engine.validation_every", "model.sfm")  # fmt: skip
VALIDATE_EVERY = 500
MAX_SKIPPED = 0.05  # fraction of the steps the GradScaler may skip
MIN_AMP_SCALE = 1.0
HEADS = ("encoder.proj_mu.", "encoder.proj_sfm.")
T_SIGMA_ROWS = ("encoder.proj_sfm.proj.weight", "encoder.proj_sfm.proj.bias")  # rows 0, 1: t_hat, log sigma2_hat
STATS = ("sfm/t_hat", "sfm/t_h", "sfm/sigma2_hat", "sfm/sigma2_h", "sfm/delta", "sfm/delta_gt_1")
LOGGED = {
    "sfm": ("dur_loss", "prior_loss", "sfm_loss", "coarse_loss", "mu_loss", "t_loss", "sigma_loss", *STATS),
    "abl": ("dur_loss", "prior_loss", "diff_loss", "coarse_loss"),
}
PEAK_LINE = re.compile(r"\[matcha\.train_engine\] peak CUDA memory allocated ([0-9.]+) GiB")
QUANTILES = (0.0, 0.1, 0.5, 0.9, 1.0)
INACTIVE_T_HAT = 0.05  # research/35: a dev-mean t_hat below this reports SFM as effectively inactive


def run(args, overrides):
    """The training run; (exit code, the peak CUDA GiB the engine printed or None). Its output is passed through."""
    cmd = [
        sys.executable,
        "-m",
        "matcha.train_engine",
        f"experiment={args.arm}",
        f"seed={args.seed}",
        f"engine.run_dir={args.out / 'run'}",
        f"engine.max_steps={args.steps}",
        "engine.log_every=1",
        f"engine.save_every={args.steps}",
        f"engine.validation_every={VALIDATE_EVERY}",
        "engine.experiment=smoke-matcha",
        *overrides,
    ]
    print("[m1_smoke]", " ".join(cmd), file=sys.stderr, flush=True)
    peak = None
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if m := PEAK_LINE.search(line):
                peak = float(m.group(1))
    return proc.returncode, peak


def run_config(run_dir):
    from matcha.engine_config import MatchaRunConfig

    return MatchaRunConfig.model_validate(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))


def build_model(c, state):
    """The model of run config ``c`` as the engine builds it (``set_seed`` of the init seed, then the adapter), on the
    CPU, the speaker map from ``state``; the global RNG is left as it was."""
    from accelerate.utils import set_seed

    from matcha.adapter import MatchaAdapter
    from ro_tts_data.speakers import SpeakerMap

    with torch.random.fork_rng(devices=[]):
        set_seed(c.engine_config().effective_init_seed)
        return MatchaAdapter(c, speakers=SpeakerMap.from_checkpoint(state)).build_model()


def m1_checks(mode, train_rows, init, model):
    """M1's own checks: (result fields, ok)."""
    missing = [r["step"] for r in train_rows if not set(LOGGED[mode]) <= set(r)]
    nonfinite = [
        (r["step"], k)
        for r in train_rows
        for k in LOGGED[mode]
        if k.startswith("sfm/") and not (isinstance(r.get(k), float) and math.isfinite(r[k]))
    ]
    stray = [r["step"] for r in train_rows if mode == "abl" and any(k.startswith("sfm/") for k in r)]
    heads = [k for k in model if k.startswith(HEADS) and k.endswith(".weight")]
    rows_moved = {k: not torch.equal(model[k][:2], init[k][:2]) for k in T_SIGMA_ROWS}
    result = {
        "rows_missing_keys": missing[:20],
        "sfm_stats_nonfinite": nonfinite[:20],
        "abl_rows_with_sfm_keys": stray[:20],
        "head_weights": len(heads),
        "head_weights_not_moved": [k for k in heads if torch.equal(model[k], init[k])],
        "t_sigma_rows_moved": rows_moved,
    }
    ok = not missing and not nonfinite and not stray and len(heads) == 4 and not result["head_weights_not_moved"]
    ok = ok and all(moved == (mode == "sfm") for moved in rows_moved.values())
    return result, ok


def _quantiles(values):
    if not values:
        return None
    t = torch.tensor(values, dtype=torch.float64)
    return {f"q{int(q * 100)}": float(torch.quantile(t, q)) for q in QUANTILES} | {"mean": float(t.mean())}


def logged_distribution(train_rows):
    """(a): the logged sfm/* batch means over the run."""
    out = {}
    for k in STATS:
        values = [r[k] for r in train_rows if isinstance(r.get(k), float) and math.isfinite(r[k])]
        out[k] = _quantiles(values) | {
            "first_100_mean": sum(values[:100]) / len(values[:100]),
            "last_100_mean": sum(values[-100:]) / len(values[-100:]),
        }
    return out


class _Zero(torch.nn.Module):
    """An estimator that returns zeros: ``compute_loss_sfm``'s statistics do not read the estimator's output."""

    def forward(self, x, *args):
        return torch.zeros_like(x)


def _datamodule(c, state):
    from matcha.train_engine import build_datamodule
    from ro_tts_data.speakers import SpeakerMap

    return build_datamodule(c, SpeakerMap.from_checkpoint(state))


def _to(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.no_grad()
def item_distribution(c, model, datamodule, device):
    """(b): per item over the validation split, eval mode, fp32."""
    from matcha.data.text_mel_datamodule import TextMelBatchCollate

    decoder, captured = model.decoder, []
    original, estimator = decoder.compute_loss_sfm, decoder.estimator

    def capture(x1, mask, xp, tp, logsigma_p, spks=None, cond=None):
        captured.append((x1, mask, xp, tp, logsigma_p, spks))
        return original(x1, mask, xp, tp, logsigma_p, spks=spks, cond=cond)

    per_item = {"t_hat": [], "sigma2_hat": [], "t_h": [], "delta": []}
    loader = torch.utils.data.DataLoader(
        datamodule.validset, batch_size=c.data.batch_size, collate_fn=TextMelBatchCollate(c.data.n_spks)
    )
    decoder.compute_loss_sfm, decoder.estimator = capture, _Zero()
    try:
        for batch in loader:
            captured.clear()
            model.get_losses_and_stats(_to(batch, device) | {"durations": None})
            ((x1, mask, xp, tp, logsigma_p, spks),) = captured
            for i in range(x1.shape[0]):  # the statistics of each item alone (they are batch means)
                one = (x1[i : i + 1], mask[i : i + 1], xp[i : i + 1], tp[i : i + 1], logsigma_p[i : i + 1])
                _, stats = original(*one, spks=None if spks is None else spks[i : i + 1])
                for k in per_item:
                    per_item[k].append(float(stats[f"sfm/{k}"]))
    finally:
        decoder.compute_loss_sfm, decoder.estimator = original, estimator
    sigma_min = decoder.sigma_min
    per_item["head_sum"] = [
        math.sqrt(s) + (1 - sigma_min) * t for t, s in zip(per_item["t_hat"], per_item["sigma2_hat"], strict=True)
    ]
    out = {k: _quantiles(v) for k, v in per_item.items()}
    n = len(per_item["delta"])
    mean_t_hat = sum(per_item["t_hat"]) / n
    return out | {
        "items": n,
        "share_delta_gt_1": sum(d > 1 for d in per_item["delta"]) / n,
        "mean_t_hat": mean_t_hat,
        "mean_t_hat_below_0.05": mean_t_hat < INACTIVE_T_HAT,
    }


def longest_batch(c, datamodule):
    """The training manifest's ``batch_size`` rows with the largest ``duration``, collated as the engine's loader
    does, and their durations."""
    from matcha.data.text_mel_datamodule import TextMelBatchCollate

    ds = datamodule.trainset
    durations = [row["duration"] for row in ds.filepaths_and_text]
    rows = sorted(range(len(ds)), key=durations.__getitem__)[-c.data.batch_size :]
    return TextMelBatchCollate(c.data.n_spks)([ds[i] for i in rows]), [durations[i] for i in rows]


_OPEN_PEAKS = []  # the running absolute CUDA peak of each open measurement, outermost first


@contextlib.contextmanager
def _measured(record, name, cuda):
    """Records the CUDA peak during the block minus the allocation at its start, and what it leaves allocated. Nests:
    a block resets the CUDA peak counter, so it first hands the peak so far to the open block around it, and its own
    peak on exit."""
    if not cuda:
        yield
        record[name] = {"peak_bytes": None, "retained_bytes": None}
        return
    torch.cuda.synchronize()
    if _OPEN_PEAKS:
        _OPEN_PEAKS[-1] = max(_OPEN_PEAKS[-1], torch.cuda.max_memory_allocated())
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _OPEN_PEAKS.append(start)
    try:
        yield
    finally:
        torch.cuda.synchronize()
        peak = max(_OPEN_PEAKS.pop(), torch.cuda.max_memory_allocated())
        if _OPEN_PEAKS:
            _OPEN_PEAKS[-1] = max(_OPEN_PEAKS[-1], peak)
    record[name] = {"peak_bytes": peak - start, "retained_bytes": torch.cuda.memory_allocated() - start}


def p4_memory(c, model, datamodule, device):
    """One training forward and backward on the longest SWARA batch at the run's precision, measured."""
    cuda = device == "cuda"
    fp16 = cuda and c.engine.mixed_precision == "fp16"
    batch, durations = longest_batch(c, datamodule)
    batch = _to(batch, device) | {"durations": None}
    record = {
        "device": device,
        "precision": "fp16" if fp16 else "fp32",
        "batch_items": len(durations),
        "max_duration_s": max(durations),
        "mel_frames_padded": int(batch["y"].shape[-1]),
        "mel_frames_max": int(batch["y_lengths"].max()),
    }
    enc = model.encoder
    smooth, stack = enc.forward_smooth, enc.encoder.forward
    n = enc.encoder.n_layers

    def measured_smooth(h, y_mask):
        with _measured(record, "forward_smooth", cuda):
            return smooth(h, y_mask)

    def measured_stack(x, x_mask, *args, layers=None, **kwargs):
        if layers is None or list(layers) != [n - 1]:  # the phone-rate layers: not measured
            return stack(x, x_mask, *args, layers=layers, **kwargs)
        with _measured(record, "layer6_frame_rate", cuda):
            return stack(x, x_mask, *args, layers=layers, **kwargs)

    model.train()
    enc.forward_smooth, enc.encoder.forward = measured_smooth, measured_stack
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
            torch.manual_seed(0)
            with _measured(record, "step", cuda):
                with torch.autocast(device, dtype=torch.float16, enabled=fp16):
                    losses, _ = model.get_losses_and_stats(batch)
                loss = sum(losses.values())
                (torch.amp.GradScaler(device).scale(loss) if fp16 else loss).backward()
    finally:
        enc.forward_smooth, enc.encoder.forward = smooth, stack
        model.zero_grad(set_to_none=True)
    record["losses_finite"] = all(math.isfinite(float(v)) for v in losses.values())
    return record


def records(args, run_dir, state, train_rows):
    """M1's checks, P4 and the distribution, from the final checkpoint."""
    mode = ARMS[args.arm]
    c = run_config(run_dir)
    init = build_model(c, state).state_dict()
    result, ok = m1_checks(mode, train_rows, init, state["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        with torch.random.fork_rng(devices=[]):
            model = build_model(c, state)
            model.load_state_dict(state["model"])
            model = model.to(device)
            datamodule = _datamodule(c, state)
            result["p4"] = p4_memory(c, model, datamodule, device)
            ok = ok and result["p4"]["losses_finite"]
            if mode == "sfm":
                model.eval()
                result["distribution"] = {
                    "logged": logged_distribution(train_rows),
                    "validation_items": item_distribution(c, model, datamodule, device),
                }
    except Exception as exc:  # a record that cannot be taken fails the verdict, with the reason
        result["records_error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    return result, ok


def check(args, code, peak_gib):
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
        "mixed_precision": precision,
        "final_amp_scale": amp_scale,
        "sfm": cfg.get("model", {}).get("sfm"),
        "s_per_step": steady_s_per_step(train_rows, args.steps),
        "peak_cuda_gib_run": peak_gib,
        "peak_rss_kib_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    ok = (
        code == 0
        and state_name == "finished"
        and step == args.steps
        and cfg.get("arm") == args.arm
        and result["steps_logged"]
        and result["validations"] == list(range(VALIDATE_EVERY, args.steps + 1, VALIDATE_EVERY))
        and not nonfinite
        and len(skipped) <= MAX_SKIPPED * args.steps
        and (precision != "fp16" or (amp_scale is not None and amp_scale >= MIN_AMP_SCALE))
    )
    if state is not None:
        n_model, bad_model = finite_tensors(state["model"])
        n_opt, bad_opt = finite_tensors(state["optimizer"])
        m1, m1_ok = records(args, run_dir, state, train_rows)
        result |= {
            "model_tensors": n_model,
            "nonfinite_model": bad_model[:20],
            "optimizer_tensors": n_opt,
            "nonfinite_optimizer": bad_opt[:20],
            **m1,
        }
        ok = ok and not (bad_model or bad_opt) and m1_ok
    else:
        ok = False
    result["last_row"] = {k: v for k, v in train_rows[-1].items() if k != "time"} if train_rows else None
    return result | {"verdict": "PASS" if ok else "FAIL"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args, overrides = ap.parse_known_args()
    keys = {o: o.lstrip("+~").split("=", 1)[0] for o in overrides}
    reserved = [o for o, k in keys.items() if any(k == r or k.startswith(r + ".") for r in RESERVED)]
    if reserved:
        sys.exit(f"overrides {reserved} would change what the checks assume; use --arm/--seed/--steps/--out")
    rotts = [o for o in overrides if "rotts" in o.lower()]
    if rotts:
        sys.exit(f"overrides {rotts} name RoTTS data: the smoke trains and validates on the Round 1 SWARA splits only")
    args.out = args.out.resolve()  # the engine runs from ROOT
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.out.mkdir(parents=True, exist_ok=True)
    result = check(args, *run(args, overrides))
    (args.out / "m1_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
