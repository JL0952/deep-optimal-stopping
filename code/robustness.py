"""
robustness.py -- How well does a trained stopping rule work when it is used
in a setting it was not trained for?

Two experiments, both with the lower bound L on 4,096,000 fresh paths:

1. Reuse across s0 (--part s0).
   The networks see only the current state Y_n = (X_n, g(n, X_n)), not s0.
   So a rule trained for one s0 can be applied to paths that start at
   another s0. For d = 2, 3, 5 every Table 1 rule (s0 = 90, 100, 110) is
   evaluated at all three s0. No training is needed: the networks saved by
   run_table.py in results/models are loaded.

2. Wrong volatility (--part sigma).
   For d = 2 and s0 = 100, the rule trained with sigma = 20% (Table 1) is
   applied to paths simulated with a different true volatility (10% and 30%).
   It is compared with a rule retrained at the true volatility. The retrained
   networks are stored in results/models/robustness.

For a given (d, s0, sigma) all rules are evaluated on the same paths (the
default seed of lower_bound), so the differences between rules are not
blurred by Monte Carlo noise.

Usage (from the project folder):
    python code/robustness.py --part s0
    python code/robustness.py --part sigma
"""

import argparse
import csv
import time
from pathlib import Path

from train import MODEL_DIR, get_networks
from lower_bound import lower_bound

R, DELTA, SIGMA, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
RESULTS = Path(__file__).resolve().parent.parent / "results"
ROBUST_MODEL_DIR = MODEL_DIR / "robustness"

# Table 1 lower bounds of the paper, used only for printing
PAPER_L = {(2, 90): 8.072, (2, 100): 13.895, (2, 110): 21.353,
           (3, 90): 11.290, (3, 100): 18.690, (3, 110): 27.564,
           (5, 90): 16.648, (5, 100): 26.156, (5, 110): 36.766}


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v
                             for k, v in row.items()})
    print(f"Saved {path}")


def part_s0():
    """Evaluate every Table 1 rule at s0 = 90, 100 and 110."""
    rows = []
    for d in (2, 3, 5):
        nets = {s: get_networks(d, s, R, DELTA, SIGMA, T, N, K, seed=0)
                for s in (90.0, 100.0, 110.0)}
        for s_eval in (90.0, 100.0, 110.0):
            own = None
            for s_train in (90.0, 100.0, 110.0):
                t0 = time.time()
                lb = lower_bound(nets[s_train], d, s_eval, R, DELTA, SIGMA,
                                 T, N, K)
                if s_train == s_eval:
                    own = lb["L"]
                rows.append({"d": d, "s0_eval": int(s_eval),
                             "s0_train": int(s_train), "L": lb["L"],
                             "se_L": lb["se"],
                             "paper_L": PAPER_L[(d, int(s_eval))],
                             "lower_s": time.time() - t0})
                print(f"d={d}  eval s0={s_eval:g}  trained at s0={s_train:g}:"
                      f"  L = {lb['L']:.4f} (se {lb['se']:.4f})")
            for row in rows[-3:]:
                row["minus_own"] = row["L"] - own
    write_csv(rows, RESULTS / "robustness_s0.csv")


def part_sigma():
    """Rule trained at sigma = 20% versus a rule retrained at the true sigma."""
    d, s0 = 2, 100.0
    rows = []
    base = get_networks(d, s0, R, DELTA, SIGMA, T, N, K, seed=0)
    for true_sigma in (0.10, 0.30):
        retrained = get_networks(
            d, s0, R, DELTA, true_sigma, T, N, K, seed=0,
            model_dir=ROBUST_MODEL_DIR / f"sigma{true_sigma:.2f}")
        results = {}
        for name, nets in (("trained_at_0.20", base),
                           ("retrained", retrained)):
            lb = lower_bound(nets, d, s0, R, DELTA, true_sigma, T, N, K)
            results[name] = lb
            print(f"true sigma={true_sigma:.2f}  rule {name:16s}:"
                  f"  L = {lb['L']:.4f} (se {lb['se']:.4f})")
        for name, lb in results.items():
            rows.append({"d": d, "s0": int(s0), "true_sigma": true_sigma,
                         "rule": name, "L": lb["L"], "se_L": lb["se"],
                         "minus_retrained": lb["L"] - results["retrained"]["L"]})
    write_csv(rows, RESULTS / "robustness_sigma.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--part", choices=["s0", "sigma"], required=True)
    args = parser.parse_args()
    part_s0() if args.part == "s0" else part_sigma()
