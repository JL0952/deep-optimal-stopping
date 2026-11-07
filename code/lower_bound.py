"""
lower_bound.py -- Lower bound L for the option price (Section 3.1, page 10).

Any stopping rule gives a lower bound: the true price is the payoff of the
BEST rule, so the payoff of our trained rule cannot be higher. We estimate

    L = E[ g(tau, X_tau) ]

by simulating fresh paths (not used in training), walking forward through
the dates, stopping at the first date where the network says stop, and
averaging the payoffs collected.

Date 0 (Remark 6, page 9): all paths start at the same x0, so the decision
at date 0 is the same on every path. We stop at 0 only if the immediate
payoff g(0, x0) is at least the estimated value of continuing.
"""

import math
import time

import torch

from simulate import simulate_paths
from payoff import payoff_matrix, mc_mean_and_se
from train import features_at, get_networks, payoff_if_continue


@torch.no_grad()
def stopped_payoff(nets, paths, g):
    """
    Walk forward n = 1, ..., N-1; on each path stop at the first date where
    the network says stop; stop at N if it never does.

    Returns (value, stop_date), each of shape (batch,).
    """
    N = g.shape[1] - 1
    value = g[:, N].clone()                     # default: stop at the last date
    stop_date = torch.full((g.shape[0],), N, dtype=torch.long)
    alive = torch.ones(g.shape[0], dtype=torch.bool)  # not yet stopped

    for n in range(1, N):
        says_stop = nets[n].decide(features_at(paths, g, n)) == 1
        stop_now = alive & says_stop
        value[stop_now] = g[stop_now, n]
        stop_date[stop_now] = n
        alive = alive & ~stop_now
    return value, stop_date


@torch.no_grad()
def lower_bound(nets, d, s0, r, delta, sigma, T, N, K,
                n_paths=4_096_000, chunk=512_000, seed=1_000_000_007):
    """
    Monte Carlo estimate of L with fresh paths, simulated in chunks to save memory.

    Returns a dict with the estimate, its standard error, the date-0 decision
    and the share of paths stopped on each date.
    """
    # Date-0 decision from an independent set of paths
    pilot = simulate_paths(100_000, d=d, s0=s0, r=r, delta=delta, sigma=sigma,
                           T=T, N=N, seed=seed - 1)
    g_pilot = payoff_matrix(pilot, K, r, T, N)
    continue_value = stopped_payoff(nets, pilot, g_pilot)[0].mean().item()
    g0 = g_pilot[0, 0].item()
    stop_at_0 = g0 >= continue_value

    if stop_at_0:
        return {"L": g0, "se": 0.0, "stop_at_0": True,
                "g0": g0, "continue_value": continue_value,
                "stop_share": [1.0] + [0.0] * N}

    values, counts = [], torch.zeros(N + 1, dtype=torch.long)
    done, k = 0, 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        paths = simulate_paths(m, d=d, s0=s0, r=r, delta=delta, sigma=sigma,
                               T=T, N=N, seed=seed + k)
        g = payoff_matrix(paths, K, r, T, N)
        value, stop_date = stopped_payoff(nets, paths, g)
        values.append(value)
        counts += torch.bincount(stop_date, minlength=N + 1)
        done += m
        k += 1

    est, se = mc_mean_and_se(torch.cat(values))
    return {"L": est, "se": se, "stop_at_0": False,
            "g0": g0, "continue_value": continue_value,
            "stop_share": (counts.double() / n_paths).tolist()}


# ---------------------------------------------------------------------------
# Self-checks: run `python code/lower_bound.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    r, delta, sigma, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
    d, s0 = 2, 100.0

    nets = get_networks(d, s0, r, delta, sigma, T, N, K, seed=0)

    # Check 1: walking forward gives exactly the same stop dates as the
    # backward recursion used in training (eq. 12)
    paths = simulate_paths(100_000, d=d, s0=s0, r=r, delta=delta,
                           sigma=sigma, T=T, N=N, seed=42)
    g = payoff_matrix(paths, K, r, T, N)
    v_fwd, s_fwd = stopped_payoff(nets, paths, g)
    v_bwd, s_bwd = payoff_if_continue(nets, paths, g, 1)
    print(f"Check 1  forward walk == backward recursion: "
          f"stop dates {torch.equal(s_fwd, s_bwd)}, payoffs {torch.equal(v_fwd, v_bwd)}")

    # Check 2: the lower bound with the paper's number of paths
    t0 = time.time()
    res = lower_bound(nets, d, s0, r, delta, sigma, T, N, K)
    t = time.time() - t0
    print(f"Check 2  date 0: g(0, x0) = {res['g0']:.3f}, continue value about "
          f"{res['continue_value']:.3f} -> stop at 0: {res['stop_at_0']}")
    print(f"         L = {res['L']:.3f} (se {res['se']:.4f}) from 4,096,000 paths,"
          f" {t:.1f}s   paper L = 13.895")
    print(f"         L - 1.96 se = {res['L'] - 1.96 * res['se']:.3f}"
          f"   (left end of the 95% interval, eq. 19)")
    share = ", ".join(f"n={i}: {p:.1%}" for i, p in enumerate(res["stop_share"]))
    print(f"         share stopped per date: {share}")

    # Check 3: lower bound must exceed the European price (11.196),
    # because "always wait until T" is just one particular stopping rule
    print(f"Check 3  L = {res['L']:.3f} > European 11.196: {res['L'] > 11.196}")
