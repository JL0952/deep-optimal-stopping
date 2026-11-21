"""
sensitivity.py -- How much do the results depend on the network size and on
the random seed?

For d = 5 and s0 = 100 (a Table 1 row), train the stopping networks with
d + 10, d + 40 and d + 100 nodes per hidden layer, each with 3 random seeds,
and compute the lower bound L on the same 4,096,000 evaluation paths.
All 9 runs are trained here (stored in results/models/sensitivity), so the
training times are comparable.
The upper bound is not computed, as it would only add cost.

Results are appended to results/sensitivity.csv (finished runs are skipped,
so an interrupted run can be restarted), and a figure is saved to
results/sensitivity.png.

Usage (from the project folder):
    python code/sensitivity.py                  # train on the CPU
    python code/sensitivity.py --device mps     # Apple GPU
    python code/sensitivity.py --device cuda    # NVIDIA GPU
    python code/sensitivity.py --plot-only      # redraw the figure from the csv
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network import StoppingNet, count_affine_params
from train import MODEL_DIR, get_networks, training_info
from lower_bound import lower_bound

R, DELTA, SIGMA, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
RESULTS = Path(__file__).resolve().parent.parent / "results"
PAPER_L = {(5, 100): 26.156}  # Table 1, d = 5, s0 = 100
# Own folder, so that all runs here are trained on the same device and the
# Table 1 networks in results/models are not reused or overwritten.
SENS_MODEL_DIR = MODEL_DIR / "sensitivity"

COLUMNS = ["d", "s0", "hidden", "seed", "params_per_date", "L", "se_L",
           "train_s", "lower_s", "device"]
DOT_COLOR = "#2a78d6"


def done_runs(path):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(int(r["hidden"]), int(r["seed"])) for r in csv.DictReader(f)}


def run_one(d, s0, hidden, seed, device):
    nets = get_networks(d, s0, R, DELTA, SIGMA, T, N, K, seed=seed,
                        hidden=hidden, model_dir=SENS_MODEL_DIR, device=device)
    info = training_info(d, s0, seed=seed, hidden=hidden,
                         model_dir=SENS_MODEL_DIR)
    t0 = time.time()
    lb = lower_bound(nets, d, s0, R, DELTA, SIGMA, T, N, K)
    return {"d": d, "s0": s0, "hidden": hidden, "seed": seed,
            "params_per_date": count_affine_params(StoppingNet(d, hidden=hidden)),
            "L": lb["L"], "se_L": lb["se"],
            "train_s": info.get("train_seconds"), "lower_s": time.time() - t0,
            "device": info.get("device", "")}


def fmt(x):
    if x is None:
        return ""
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def summarize_and_plot(csv_path, png_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    d, s0 = int(rows[0]["d"]), float(rows[0]["s0"])
    sizes = sorted({int(r["hidden"]) for r in rows})

    print(f"\nd = {d}, s0 = {s0:g}   (paper L = {PAPER_L.get((d, int(s0)), float('nan'))})")
    print(" nodes  runs  mean L   min L    max L    spread   mean train time")
    by_size = {}
    for h in sizes:
        rs = [r for r in rows if int(r["hidden"]) == h]
        Ls = [float(r["L"]) for r in rs]
        ts = [float(r["train_s"]) for r in rs if r["train_s"]]
        by_size[h] = (Ls, ts)
        print(f" {h:5d}  {len(Ls):4d}  {statistics.mean(Ls):7.3f}  {min(Ls):7.3f}"
              f"  {max(Ls):7.3f}  {max(Ls) - min(Ls):6.3f}"
              f"   {statistics.mean(ts) if ts else float('nan'):7.1f}s")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.0), constrained_layout=True)
    x = range(len(sizes))
    for i, h in enumerate(sizes):
        Ls, ts = by_size[h]
        ax1.scatter([i] * len(Ls), Ls, color=DOT_COLOR, s=22, zorder=3)
        ax1.hlines(statistics.mean(Ls), i - 0.2, i + 0.2, color="#1a1a19", lw=1.5)
        if ts:
            ax2.scatter([i] * len(ts), ts, color=DOT_COLOR, s=22, zorder=3)
            ax2.hlines(statistics.mean(ts), i - 0.2, i + 0.2, color="#1a1a19", lw=1.5)
    paper = PAPER_L.get((d, int(s0)))
    if paper is not None:
        ax1.axhline(paper, color="#555555", ls="--", lw=1)
        ax1.annotate("paper", (len(sizes) - 0.5, paper), xytext=(0, 3),
                     textcoords="offset points", ha="right", va="bottom",
                     fontsize=8, color="#555555")
    labels = [f"d+{h - d}\n({h})" for h in sizes]
    for ax in (ax1, ax2):
        ax.set_xticks(list(x), labels)
        ax.set_xlim(-0.5, len(sizes) - 0.5)
        ax.set_xlabel("Nodes per hidden layer")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax1.set_ylabel("Lower bound L")
    ax1.set_title("Lower bound (dot = one seed, bar = mean)", fontsize=9)
    ax2.set_ylabel("Training time (s)")
    ax2.set_title("Training time", fontsize=9)
    fig.savefig(png_path, dpi=200)
    print(f"Saved {png_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=5)
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--extra", type=int, nargs="+", default=[10, 40, 100],
                        help="hidden layer size minus d")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    csv_path = RESULTS / "sensitivity.csv"
    png_path = RESULTS / "sensitivity.png"
    RESULTS.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        done = done_runs(csv_path)
        new_file = not csv_path.exists()
        for extra in args.extra:
            hidden = args.d + extra
            for seed in args.seeds:
                if (hidden, seed) in done:
                    print(f"hidden = {hidden}, seed = {seed}: already done, skipped")
                    continue
                print(f"\n=== d = {args.d}, s0 = {args.s0:g}, hidden = {hidden},"
                      f" seed = {seed} ===", flush=True)
                row = run_one(args.d, args.s0, hidden, seed, args.device)
                with open(csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    if new_file:
                        writer.writerow(COLUMNS)
                        new_file = False
                    writer.writerow([fmt(row[c]) for c in COLUMNS])
                print(f"L = {row['L']:.3f} (se {row['se_L']:.4f})", flush=True)

    summarize_and_plot(csv_path, png_path)


if __name__ == "__main__":
    main()
