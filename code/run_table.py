"""
run_table.py -- Reproduce Table 1 of the paper (page 16): Bermudan max-call
options on d symmetric assets with r = 5%, delta = 10%, sigma = 20%, rho = 0,
K = 100, T = 3, N = 9.

For every (d, s0) it trains the networks (or loads them from results/models),
computes the lower bound L, the upper bound U, the point estimate (L + U) / 2
and the 95% confidence interval, and appends one row to
results/table1_reproduction.csv. Rows already in the file are skipped, so an
interrupted run can simply be started again.

Usage (from the project folder):
    python code/run_table.py                    # d = 2, 3, 5 and s0 = 90, 100, 110
    python code/run_table.py --dims 10          # add d = 10
"""

import argparse
import csv
import time
from pathlib import Path

from train import get_networks, training_seconds
from lower_bound import lower_bound
from upper_bound import upper_bound, confidence_interval

R, DELTA, SIGMA, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
OUT = Path(__file__).resolve().parent.parent / "results" / "table1_reproduction.csv"

# Table 1 of the paper: (L, U, point estimate, CI low, CI high, literature).
# The literature value is a single number for d = 2, 3 and an interval for
# d = 5; it is not available for d = 10.
PAPER = {
    (2, 90): (8.072, 8.075, 8.074, 8.060, 8.081, (8.075, 8.075)),
    (2, 100): (13.895, 13.903, 13.899, 13.880, 13.910, (13.902, 13.902)),
    (2, 110): (21.353, 21.346, 21.349, 21.336, 21.354, (21.345, 21.345)),
    (3, 90): (11.290, 11.283, 11.287, 11.276, 11.290, (11.29, 11.29)),
    (3, 100): (18.690, 18.691, 18.690, 18.673, 18.699, (18.69, 18.69)),
    (3, 110): (27.564, 27.581, 27.573, 27.545, 27.591, (27.58, 27.58)),
    (5, 90): (16.648, 16.640, 16.644, 16.633, 16.648, (16.620, 16.653)),
    (5, 100): (26.156, 26.162, 26.159, 26.138, 26.174, (26.115, 26.164)),
    (5, 110): (36.766, 36.777, 36.772, 36.745, 36.789, (36.710, 36.798)),
    (10, 90): (26.208, 26.272, 26.240, 26.189, 26.289, (None, None)),
    (10, 100): (38.321, 38.353, 38.337, 38.300, 38.367, (None, None)),
    (10, 110): (50.857, 50.914, 50.886, 50.834, 50.937, (None, None)),
}

COLUMNS = ["d", "s0", "L", "se_L", "U", "se_U", "point", "ci_low", "ci_high",
           "train_s", "lower_s", "upper_s",
           "paper_L", "paper_U", "paper_point", "paper_ci_low", "paper_ci_high",
           "literature_low", "literature_high", "point_minus_paper"]


def done_rows(path):
    """Set of (d, s0) already stored in the csv file."""
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(int(row["d"]), float(row["s0"])) for row in csv.DictReader(f)}


def run_row(d, s0, K_U, J):
    """Compute one row of the table and return it as a dict."""
    nets = get_networks(d, s0, R, DELTA, SIGMA, T, N, K, seed=0)
    train_s = training_seconds(d, s0, seed=0)

    t0 = time.time()
    lb = lower_bound(nets, d, s0, R, DELTA, SIGMA, T, N, K)
    lower_s = time.time() - t0

    t0 = time.time()
    ub = upper_bound(nets, d, s0, R, DELTA, SIGMA, T, N, K, K_U=K_U, J=J)
    upper_s = time.time() - t0

    lo, hi = confidence_interval(lb["L"], lb["se"], ub["U"], ub["se"])
    point = 0.5 * (lb["L"] + ub["U"])
    pL, pU, pP, plo, phi, (lit_lo, lit_hi) = PAPER[(d, int(s0))]
    return {"d": d, "s0": s0, "L": lb["L"], "se_L": lb["se"],
            "U": ub["U"], "se_U": ub["se"], "point": point,
            "ci_low": lo, "ci_high": hi,
            "train_s": train_s, "lower_s": lower_s, "upper_s": upper_s,
            "paper_L": pL, "paper_U": pU, "paper_point": pP,
            "paper_ci_low": plo, "paper_ci_high": phi,
            "literature_low": lit_lo, "literature_high": lit_hi,
            "point_minus_paper": point - pP}


def fmt(x):
    return "" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument("--s0", type=float, nargs="+", default=[90, 100, 110])
    parser.add_argument("--KU", type=int, default=1024)
    parser.add_argument("--J", type=int, default=16_384)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = done_rows(args.out)
    new_file = not args.out.exists()

    for d in args.dims:
        for s0 in args.s0:
            if (d, float(s0)) in done:
                print(f"d = {d}, s0 = {s0:g}: already in {args.out.name}, skipped")
                continue
            print(f"\n=== d = {d}, s0 = {s0:g} ===", flush=True)
            row = run_row(d, s0, args.KU, args.J)
            with open(args.out, "a", newline="") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(COLUMNS)
                    new_file = False
                writer.writerow([fmt(row[c]) for c in COLUMNS])
            print(f"L = {row['L']:.3f}  U = {row['U']:.3f}  point = {row['point']:.3f}"
                  f"  CI = [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
                  f"  | paper point = {row['paper_point']:.3f}"
                  f"  difference = {row['point_minus_paper']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
