"""
train.py -- Train the stopping decisions f_1, ..., f_{N-1} by backward induction.

Implements Section 2.3 (pages 6-9) of Becker, Cheridito and Jentzen (2019).

For n = N-1, N-2, ..., 1 (backward):
  1. simulate a fresh batch of paths
  2. on each path, compute the payoff obtained if we do NOT stop at n and
     afterwards follow the already trained decisions f_{n+1}, ..., f_{N-1}
     (and stop at N if no one says stop)                       -> "later"
  3. the realized reward of the soft decision F at date n is (eq. 15)
         reward = g(n, X_n) * F(Y_n) + later * (1 - F(Y_n))
  4. take one Adam step that increases the average reward
Repeat steps 1-4 for `steps` iterations, then freeze the network for date n.

Date 0 needs no network: all paths start at the same point, so the decision
f_0 is a constant (Remark 6, page 9); it is handled in lower_bound.py.

Choices not given in the paper: the learning rate schedule, and drawing a
fresh batch of paths at every step for every date.
"""

import json
import time
from pathlib import Path

import torch

from simulate import simulate_paths
from payoff import payoff_matrix, mc_mean_and_se
from network import StoppingNet, make_features

# Trained weights are stored here (not tracked by git; they can be regenerated)
MODEL_DIR = Path(__file__).resolve().parent.parent / "results" / "models"


def features_at(paths, g, n):
    """Network input Y_n = (X_n, g(n, X_n)) on every path, shape (batch, d+1)."""
    return make_features(paths[:, n, :], g[:, n])


@torch.no_grad()
def payoff_if_continue(nets, paths, g, start):
    """
    Payoff collected when we follow the trained decisions from date `start` on.

    The stopping date is the first n >= start with f_n = 1, or N if there is none.
    It is computed backward with tau_n = n * f_n + tau_{n+1} * (1 - f_n), eq. (12):
    a later "stop" is overwritten by an earlier one, so the first one survives.

    Returns (value, stop_date), each of shape (batch,).
    """
    N = g.shape[1] - 1
    value = g[:, N].clone()
    stop_date = torch.full((g.shape[0],), N, dtype=torch.long, device=g.device)
    for n in range(N - 1, start - 1, -1):
        stop = nets[n].decide(features_at(paths, g, n)) == 1
        value = torch.where(stop, g[:, n], value)
        stop_date = torch.where(stop, torch.full_like(stop_date, n), stop_date)
    return value, stop_date


def learning_rate(step, steps):
    """Piecewise constant schedule: large steps first, small steps at the end."""
    if step < steps // 3:
        return 0.05
    if step < 2 * steps // 3:
        return 0.005
    return 0.0005


def train_networks(d, s0, r, delta, sigma, T, N, K,
                   batch=8192, steps=None, hidden=None, seed=0, verbose=True,
                   device="cpu"):
    """
    Train one StoppingNet per date n = 1, ..., N-1.

    device : "cpu", "mps" (Apple GPU) or "cuda" (NVIDIA GPU). Only training
             runs there; the returned networks are always on the CPU.
             Random numbers differ between devices, so the trained weights
             (and the bounds) differ slightly from a CPU run with the same seed.

    Returns a dict {n: trained network in eval mode}.
    """
    if steps is None:
        steps = 3000 + d  # Section 4.1, page 14
    torch.manual_seed(seed)  # network initialization
    nets = {}
    path_seed = seed * 10_000_000  # every batch gets its own seed

    for n in range(N - 1, 0, -1):
        t0 = time.time()
        net = StoppingNet(d, hidden=hidden).to(device)
        opt = torch.optim.Adam(net.parameters())
        net.train()

        for step in range(steps):
            for group in opt.param_groups:
                group["lr"] = learning_rate(step, steps)

            path_seed += 1
            paths = simulate_paths(batch, d=d, s0=s0, r=r, delta=delta,
                                   sigma=sigma, T=T, N=N, seed=path_seed,
                                   device=device)
            g = payoff_matrix(paths, K, r, T, N)
            later, _ = payoff_if_continue(nets, paths, g, n + 1)

            F = net(features_at(paths, g, n))
            reward = g[:, n] * F + later * (1.0 - F)  # eq. (15)
            loss = -reward.mean()  # maximize reward = minimize -reward

            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        nets[n] = net
        if verbose:
            print(f"  date n = {n}: final batch reward = {-loss.item():7.3f}"
                  f"   time {time.time() - t0:5.1f}s")
    return {n: net.cpu() for n, net in nets.items()}


def save_networks(nets, path):
    """Save the trained weights of all dates to one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({n: net.state_dict() for n, net in nets.items()}, path)


def load_networks(path, d, hidden=None):
    """Load networks saved by save_networks; returned in eval mode."""
    states = torch.load(path, map_location="cpu")
    nets = {}
    for n, state in states.items():
        net = StoppingNet(d, hidden=hidden)
        net.load_state_dict(state)
        net.eval()
        nets[n] = net
    return nets


def get_networks(d, s0, r, delta, sigma, T, N, K, seed=0, hidden=None,
                 model_dir=MODEL_DIR, device="cpu"):
    """
    Load trained networks from disk if available, otherwise train and save.
    The training time is stored next to the weights in a small .json file.
    """
    path = model_path(d, s0, seed, hidden, model_dir)
    if path.exists():
        print(f"Loading trained networks from {path}")
        return load_networks(path, d, hidden)
    print(f"Training networks (will be saved to {path})")
    t0 = time.time()
    nets = train_networks(d, s0, r, delta, sigma, T, N, K,
                          hidden=hidden, seed=seed, device=device)
    seconds = time.time() - t0
    print(f"Training time {seconds:.1f}s on {device}")
    save_networks(nets, path)
    path.with_suffix(".json").write_text(
        json.dumps({"train_seconds": seconds, "device": device}))
    return nets


def model_path(d, s0, seed=0, hidden=None, model_dir=MODEL_DIR):
    """File name of the cached networks for one setting."""
    return Path(model_dir) / f"d{d}_s0{s0:g}_h{hidden or d + 40}_seed{seed}.pt"


def training_seconds(d, s0, seed=0, hidden=None, model_dir=MODEL_DIR):
    """Training time recorded by get_networks, or None if not recorded."""
    info = training_info(d, s0, seed, hidden, model_dir)
    return info.get("train_seconds")


def training_info(d, s0, seed=0, hidden=None, model_dir=MODEL_DIR):
    """Contents of the .json file saved next to the weights ({} if missing)."""
    info = model_path(d, s0, seed, hidden, model_dir).with_suffix(".json")
    if not info.exists():
        return {}
    data = json.loads(info.read_text())
    data.setdefault("device", "cpu")  # files written before device support
    return data


# ---------------------------------------------------------------------------
# Self-check: run `python code/train.py`
# Train for d = 2, s0 = 100 (Table 1), then a quick lower-bound estimate on
# fresh paths. The paper reports L = 13.895 for this case.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    r, delta, sigma, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
    d, s0 = 2, 100.0

    print(f"Training d = {d}, s0 = {s0}, {3000 + d} steps per date, batch 8192")
    t0 = time.time()
    nets = train_networks(d, s0, r, delta, sigma, T, N, K, seed=0)
    print(f"Total training time {time.time() - t0:.1f}s")

    # Quick check on 200,000 fresh paths (lower_bound.py will use more)
    paths = simulate_paths(200_000, d=d, s0=s0, r=r, delta=delta,
                           sigma=sigma, T=T, N=N, seed=123_456_789)
    g = payoff_matrix(paths, K, r, T, N)
    value, stop_date = payoff_if_continue(nets, paths, g, 1)
    est, se = mc_mean_and_se(value)
    print(f"\nQuick lower bound: {est:.3f} (se {se:.3f})"
          f"   paper L = 13.895, European only = 11.20")
    counts = torch.bincount(stop_date, minlength=N + 1)[1:]
    share = ", ".join(f"n={i + 1}: {c / len(stop_date):.1%}"
                      for i, c in enumerate(counts.tolist()))
    print(f"Share of paths stopped on each date: {share}")
