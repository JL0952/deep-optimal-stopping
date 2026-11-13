"""
upper_bound.py -- Upper bound U for the option price (Section 3.2, pages 10-12).

Part 1 (this file so far): continuation values.

For an outer path z and a date n, the continuation value is
    C_n = E[ g(tau_{n+1}, X_{tau_{n+1}}) | X_n = z_n ],
the expected payoff if we do NOT stop at date n and afterwards follow the
trained decisions f_{n+1}, ..., f_N. There is no formula for it, so it is
estimated by nested simulation (page 11): from the point z_n, simulate J
continuation paths for dates n+1, ..., N, follow the trained decisions on each
of them, and average the payoffs collected.
"""

import time

import torch

from simulate import simulate_paths
from payoff import payoff_matrix
from train import payoff_if_continue


def simulate_from(start, n, J, r, delta, sigma, T, N, seed):
    """
    Simulate J continuation paths from every start state at date n.

    start : tensor (B, d), the states z_n of B outer paths at date n

    Returns a tensor (B * J, N + 1, d). Rows b*J, ..., b*J + J - 1 start from
    start[b]. Dates 0, ..., n are filled with the start state (they are never
    used); dates n+1, ..., N are freshly simulated.

    Geometric Brownian motion is multiplicative, so a path started at s equals
    s times a path started at 1. We simulate from 1 and rescale.
    """
    B, d = start.shape
    dt = T / N
    steps = N - n
    rel = simulate_paths(B * J, d=d, s0=1.0, r=r, delta=delta, sigma=sigma,
                         T=steps * dt, N=steps, seed=seed)       # (B*J, steps+1, d)
    s = start.repeat_interleave(J, dim=0).unsqueeze(1)          # (B*J, 1, d)
    future = s * rel                                             # dates n, ..., N
    past = s.expand(B * J, n, d)                                 # dates 0, ..., n-1
    return torch.cat([past, future], dim=1)


@torch.no_grad()
def continuation_values(nets, z, r, delta, sigma, T, N, K, J,
                        max_rows=1_000_000, seed=0):
    """
    Nested Monte Carlo estimate of C_n on every outer path.

    z : tensor (K_U, N + 1, d) of outer paths

    Returns a tensor (K_U, N); entry [k, n] estimates C_n on path k,
    for n = 0, ..., N - 1 (C_N is never needed).
    """
    K_U = z.shape[0]
    C = torch.empty(K_U, N, dtype=torch.float64)
    per_chunk = max(1, max_rows // J)  # outer paths handled at once
    call = 0
    for n in range(N):
        for a in range(0, K_U, per_chunk):
            b = min(a + per_chunk, K_U)
            paths = simulate_from(z[a:b, n, :], n, J, r, delta, sigma, T, N,
                                  seed=seed + call)
            call += 1
            g = payoff_matrix(paths, K, r, T, N)
            value, _ = payoff_if_continue(nets, paths, g, n + 1)
            C[a:b, n] = value.double().view(b - a, J).mean(dim=1)
    return C


# ---------------------------------------------------------------------------
# Self-checks: run `python code/upper_bound.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import math
    from payoff import max_call_two_assets_price
    from train import get_networks

    r, delta, sigma, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
    d, s0 = 2, 100.0
    nets = get_networks(d, s0, r, delta, sigma, T, N, K, seed=0)

    # A few outer paths, independent of training and of the lower bound
    K_U, J = 8, 16_384
    z = simulate_paths(K_U, d=d, s0=s0, r=r, delta=delta, sigma=sigma,
                       T=T, N=N, seed=2_000_000_011)

    t0 = time.time()
    C = continuation_values(nets, z, r, delta, sigma, T, N, K, J,
                            seed=3_000_000_000)
    print(f"Continuation values for {K_U} outer paths, J = {J}:"
          f" {time.time() - t0:.1f}s")

    # Check 1: at date N-1 = 8 the only continuation is to stop at N = 9,
    # so C_8 = discounted European max-call with 1/3 year left (closed form).
    t8 = (N - 1) * T / N
    print("\nCheck 1  C_8 versus closed form (discounted to time 0)")
    for k in range(4):
        x1, x2 = z[k, N - 1].tolist()
        exact = math.exp(-r * t8) * max_call_two_assets_price(
            x1, x2, K, r, delta, delta, sigma, sigma, 0.0, T - t8)
        print(f"   path {k}: z_8 = ({x1:6.2f}, {x2:6.2f})   "
              f"nested MC = {C[k, N - 1]:7.3f}   closed form = {exact:7.3f}")

    # Check 2: at date 0 every outer path is at (100, 100), so C_0 is the
    # value of following the trained rule from the start = the lower bound.
    print(f"\nCheck 2  C_0 on all {K_U} paths: "
          + ", ".join(f"{c:.3f}" for c in C[:, 0].tolist()))
    print(f"         average {C[:, 0].mean():.3f}   lower bound L = 13.885"
          f"   (each uses only {J} paths, so +-0.2 is normal)")

    # Show one outer path with its payoffs and continuation values
    g = payoff_matrix(z, K, r, T, N)
    print("\nOuter path 0: date, prices, payoff g_n, continuation value C_n")
    for n in range(N + 1):
        a, b = z[0, n].tolist()
        c = f"{C[0, n]:7.3f}" if n < N else "      -"
        print(f"   n = {n}   ({a:6.2f}, {b:6.2f})   g = {g[0, n]:7.3f}   C = {c}")
