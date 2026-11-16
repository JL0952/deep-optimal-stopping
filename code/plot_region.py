"""
plot_region.py -- Exercise region of the trained stopping rule (d = 2).

For a few exercise dates n, ask the trained network f_n "stop or continue?"
on a grid of price pairs (S1, S2) from 60 to 160, and colour each grid point
by the answer. The figure is saved to results/exercise_region.png.

The networks are the ones trained for Table 1 (d = 2, s0 = 100); they are
loaded from results/models or trained if missing.

Usage (from the project folder):
    python code/plot_region.py
    python code/plot_region.py --dates 1 4 8 --s0 100
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import torch

from simulate import simulate_paths
from payoff import max_call_payoff, payoff_matrix
from network import make_features
from train import get_networks, features_at

R, DELTA, SIGMA, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
OUT = Path(__file__).resolve().parent.parent / "results" / "exercise_region.png"

CONTINUE_COLOR = "#2a78d6"  # blue
STOP_COLOR = "#eb6834"      # orange


def decision_grid(net, n, lo=60.0, hi=160.0, points=401):
    """
    Hard decision f_n on a grid of (S1, S2).

    Returns (s, stop) where s is the 1-D price grid and stop[i, j] is 1 if the
    network stops at S1 = s[j], S2 = s[i] (row = S2, so it plots with S2 up).
    """
    s = torch.linspace(lo, hi, points)
    s2, s1 = torch.meshgrid(s, s, indexing="ij")
    x = torch.stack([s1.reshape(-1), s2.reshape(-1)], dim=-1)
    g = max_call_payoff(x, n * T / N, K, R)
    stop = net.decide(make_features(x, g)).reshape(points, points)
    return s, stop


def stop_share_on_paths(nets, dates, s0, n_paths=100_000, seed=7):
    """Share of simulated paths whose state at date n lies in the stop region."""
    paths = simulate_paths(n_paths, d=2, s0=s0, r=R, delta=DELTA, sigma=SIGMA,
                           T=T, N=N, seed=seed)
    g = payoff_matrix(paths, K, R, T, N)
    return {n: nets[n].decide(features_at(paths, g, n)).float().mean().item()
            for n in dates}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    nets = get_networks(2, args.s0, R, DELTA, SIGMA, T, N, K, seed=0)
    cmap = ListedColormap([CONTINUE_COLOR, STOP_COLOR])

    # A sample of simulated states, to show where the decision actually matters
    sample = simulate_paths(1500, d=2, s0=args.s0, r=R, delta=DELTA, sigma=SIGMA,
                            T=T, N=N, seed=11)

    fig, axes = plt.subplots(1, len(args.dates), figsize=(3.0 * len(args.dates), 3.9),
                             sharey=True, constrained_layout=True)
    for ax, n in zip(axes, args.dates):
        s, stop = decision_grid(nets[n], n)
        lo, hi = s[0].item(), s[-1].item()
        ax.imshow(stop.numpy(), origin="lower", extent=[lo, hi, lo, hi],
                  cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.plot([lo, hi], [lo, hi], color="#555555", lw=1, ls="--")       # S1 = S2
        ax.axvline(K, color="#555555", lw=0.8, ls=":")                    # strike
        ax.axhline(K, color="#555555", lw=0.8, ls=":")
        inside = ((sample[:, n] >= lo) & (sample[:, n] <= hi)).all(dim=1)
        pts = sample[inside, n]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color="#1a1a19", alpha=0.45,
                   linewidths=0)
        ax.set_title(f"n = {n}  (t = {n * T / N:.2f} years)", fontsize=10)
        ax.set_xlabel("Price of asset 1")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Price of asset 2")
    fig.legend(handles=[Patch(color=STOP_COLOR, label="stop (exercise)"),
                        Patch(color=CONTINUE_COLOR, label="continue"),
                        Line2D([], [], ls="", marker="o", ms=3, color="#1a1a19",
                               label="simulated prices at date n")],
               loc="outside lower center", ncol=3, frameon=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out}")

    # Numbers for the report: how much of the grid and of the simulated
    # states at each date fall into the stop region.
    shares = stop_share_on_paths(nets, args.dates, args.s0)
    for n in args.dates:
        _, stop = decision_grid(nets[n], n)
        print(f"n = {n}: stop on {stop.float().mean().item():5.1%} of the grid,"
              f" on {shares[n]:5.1%} of simulated states at date n")


if __name__ == "__main__":
    main()
