"""D1b dry run (docs/collab/contract/D1-brief.md §6; research/35 §4): the D1 head on a bimodal 1-D toy, before any
threshold is fixed. It prints numbers only; THESIS signs the thresholds after reading them.

Design (the brief's, with the budget fixed here):

- **Data.** Every token's condition is the same fixed vector (256 channels, R1-spk's ``x_dp`` width; drawn once from
  seed 0 and shared by every seed), so the condition carries no mode information. Each token's target log-duration is
  drawn independently from the 50/50 mixture of N(log 3, 0.08^2) and N(log 9, 0.08^2). Masks are all ones.
- **Models.** The D1 head (``FlowMatchingDurationPrediction``: filter 256, kernel 3, dropout 0.1, sigma_min 1e-4) and
  a deterministic predictor of the same width (the fork's ``DurationPredictor``, R1-spk's ``proj_w``: filter 256,
  kernel 3, dropout 0.1) trained on its MSE (``matcha.utils.model.duration_loss``).
- **Training budget (fixed):** ``STEPS`` = 4,000 steps of a batch of 16 sequences x 64 tokens (1,024 target draws per
  step), Adam with Matcha's settings (lr 1e-4, no weight decay; configs/model/optimizer/adam.yaml), CPU fp32. Both
  models see the same target batch at every step (paired within a seed).
- **Sampling.** 4,096 tokens (64 sequences x 64) at the pinned NFE 10 / temperature 0.667, the noise from a
  ``torch.Generator`` seeded with the seed; the deterministic predictor's eval-mode output on the same tokens.
- **Seeds 1, 2, 3.** Per seed, the global generator (model inits, dropout, the head's training draws) is seeded with
  the seed, the data generator with 1000 + seed. The replicate is the seed (a trained model), not the token: the 4,096
  samples describe one trained head each, so the 3-seed spread is the replication.

Reported per seed: the fraction of samples within ±0.35 of log 3 and of log 9, the fraction within ±0.35 of the
mixture's log-mean log sqrt(27) (these windows overlap the mode windows by 0.15 on each side, as the brief defines
them), the mass split by nearest mode (below / above log sqrt(27)), the samples' mean and SD in log space, the
deterministic predictor's max |pred - log sqrt(27)|, and both models' mean training loss over the last 200 steps.

    python scripts/d1b_toy.py [--steps N] [--json out.json]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcha.models.components.duration_predictors import FlowMatchingDurationPrediction
from matcha.models.components.text_encoder import DurationPredictor
from matcha.utils.model import duration_loss

SEEDS = (1, 2, 3)
STEPS = 4000
BATCH, TOKENS = 16, 64
LR = 1e-4
WIDTH = 256  # condition channels: R1-spk's x_dp (192 + 64 speaker channels)
HEAD = {"filter_channels": 256, "kernel_size": 3, "p_dropout": 0.1, "sigma_min": 1e-4, "n_timesteps": 10,
        "temperature": 0.667}  # fmt: skip
MODES = (math.log(3.0), math.log(9.0))
SD = 0.08
LOG_MEAN = math.log(math.sqrt(27.0))
WINDOW = 0.35
N_SAMPLE_SEQ = 64  # x TOKENS = 4,096 samples
TAIL = 200


def condition() -> torch.Tensor:
    """The one fixed condition vector, (WIDTH,), shared by every token and every seed."""
    return torch.randn(WIDTH, generator=torch.Generator().manual_seed(0))


def targets(g: torch.Generator, n_seq: int) -> torch.Tensor:
    """(n_seq, 1, TOKENS) log-durations from the 50/50 mixture of N(log 3, SD^2) and N(log 9, SD^2)."""
    which = torch.rand(n_seq, 1, TOKENS, generator=g) < 0.5
    mu = torch.where(which, MODES[0], MODES[1])
    return mu + SD * torch.randn(n_seq, 1, TOKENS, generator=g)


def run_seed(seed: int, steps: int) -> dict:
    torch.manual_seed(seed)
    head = FlowMatchingDurationPrediction(in_channels=WIDTH, **HEAD)
    det = DurationPredictor(WIDTH, HEAD["filter_channels"], HEAD["kernel_size"], HEAD["p_dropout"])
    opt_head = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=0.0)
    opt_det = torch.optim.Adam(det.parameters(), lr=LR, weight_decay=0.0)
    data = torch.Generator().manual_seed(1000 + seed)
    cond = condition()[None, :, None].expand(BATCH, WIDTH, TOKENS).contiguous()
    mask = torch.ones(BATCH, 1, TOKENS)
    lengths = torch.full((BATCH,), TOKENS)
    head.train(), det.train()
    losses_head, losses_det = [], []
    start = time.time()
    for _ in range(steps):
        x1 = targets(data, BATCH)
        loss_h = head.compute_loss(x1, cond, mask)
        opt_head.zero_grad(set_to_none=True)
        loss_h.backward()
        opt_head.step()
        loss_d = duration_loss(det(cond, mask), x1, lengths)
        opt_det.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_det.step()
        losses_head.append(float(loss_h))
        losses_det.append(float(loss_d))
    train_s = time.time() - start

    head.eval(), det.eval()
    cond_s = condition()[None, :, None].expand(N_SAMPLE_SEQ, WIDTH, TOKENS).contiguous()
    mask_s = torch.ones(N_SAMPLE_SEQ, 1, TOKENS)
    samples = head(cond_s, mask_s, torch.Generator().manual_seed(seed)).flatten().double()
    with torch.no_grad():
        pred = det(cond_s, mask_s).flatten().double()
    near = lambda c: float(((samples - c).abs() <= WINDOW).double().mean())  # noqa: E731
    low = float((samples < LOG_MEAN).double().mean())
    return {
        "seed": seed,
        "n_samples": samples.numel(),
        "frac_within_mode_log3": near(MODES[0]),
        "frac_within_mode_log9": near(MODES[1]),
        "frac_within_log_mean": near(LOG_MEAN),
        "mass_nearest_log3": low,
        "mass_nearest_log9": 1.0 - low,
        "sample_mean_log": float(samples.mean()),
        "sample_sd_log": float(samples.std()),
        "det_max_abs_dev_from_log_mean": float((pred - LOG_MEAN).abs().max()),
        "det_mean_pred": float(pred.mean()),
        "head_train_loss_last200": sum(losses_head[-TAIL:]) / TAIL,
        "det_train_loss_last200": sum(losses_det[-TAIL:]) / TAIL,
        "train_seconds": round(train_s, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    print(f"D1b dry run: torch {torch.__version__}, threads {torch.get_num_threads()}, steps {args.steps}, batch "
          f"{BATCH}x{TOKENS}, Adam lr {LR}, head {HEAD}, modes log3={MODES[0]:.4f} log9={MODES[1]:.4f} sd {SD}, "
          f"log-mean {LOG_MEAN:.4f}, window ±{WINDOW}")  # fmt: skip
    rows = [run_seed(s, args.steps) for s in SEEDS]
    cols = list(rows[0])
    print("\t".join(cols))
    for r in rows:
        print("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
