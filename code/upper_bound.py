"""
upper_bound.py -- Upper bound U for the option price (Section 3.2, pages 10-12)
and the confidence interval (Section 3.3, page 13).

Part 1: continuation values.

For an outer path z and a date n, the continuation value is
    C_n = E[ g(tau_{n+1}, X_{tau_{n+1}}) | X_n = z_n ],
the expected payoff if we do NOT stop at date n and afterwards follow the
trained decisions f_{n+1}, ..., f_N. There is no formula for it, so it is
estimated by nested simulation (page 11): from the point z_n, simulate J
continuation paths for dates n+1, ..., N, follow the trained decisions on each
of them, and average the payoffs collected.

Part 2: the martingale M and the upper bound (eqs. 17-18).

The value of holding the option on date n under the trained rule is
    V_n = f_n g_n + (1 - f_n) C_n        (stop: take g_n; continue: worth C_n)
and the "luck" on date n is what it is actually worth minus what was expected
the day before:
    M_0 = 0,   M_n - M_{n-1} = V_n - C_{n-1},   n = 1, ..., N.
Then U = E[ max_n (g_n - M_n) ] is an upper bound for the price.

Part 3: confidence interval (eq. 19)
    [ L - z * se_L ,  U + z * se_U ],   z = 1.96 for 95%.
"""

import time

import torch

from simulate import simulate_paths
from payoff import payoff_matrix, mc_mean_and_se
from train import features_at, payoff_if_continue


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


@torch.no_grad()
def martingale(nets, z, g, C):
    """
    Luck process M on every outer path, eq. (18).

    z : outer paths (K_U, N + 1, d);  g : payoffs (K_U, N + 1);  C : (K_U, N)
    Returns M of shape (K_U, N + 1), double precision, with M[:, 0] = 0.
    """
    K_U, N = C.shape
    g = g.double()
    M = torch.zeros(K_U, N + 1, dtype=torch.float64)
    for n in range(1, N + 1):
        if n < N:
            f = nets[n].decide(features_at(z, g.float(), n)).double()
            value_today = f * g[:, n] + (1.0 - f) * C[:, n]
        else:
            value_today = g[:, N]  # must stop at the last date (f_N = 1)
        M[:, n] = M[:, n - 1] + value_today - C[:, n - 1]
    return M


@torch.no_grad()
def upper_bound(nets, d, s0, r, delta, sigma, T, N, K,
                K_U=1024, J=16_384, seed=2_000_000_011):
    """
    Monte Carlo estimate of U = E[ max_n (g_n - M_n) ] (eq. 17).

    Returns a dict with the estimate, its standard error and the pieces used.
    """
    z = simulate_paths(K_U, d=d, s0=s0, r=r, delta=delta, sigma=sigma,
                       T=T, N=N, seed=seed)
    g = payoff_matrix(z, K, r, T, N)
    C = continuation_values(nets, z, r, delta, sigma, T, N, K, J,
                            seed=seed + 1_000_000_000)
    M = martingale(nets, z, g, C)
    per_path = (g.double() - M).max(dim=1).values
    est, se = mc_mean_and_se(per_path)
    return {"U": est, "se": se, "z": z, "g": g, "C": C, "M": M,
            "per_path": per_path}


def confidence_interval(L, se_L, U, se_U, z=1.96):
    """Eq. (19): left end from the lower bound, right end from the upper bound."""
    return L - z * se_L, U + z * se_U


# ---------------------------------------------------------------------------
# Self-checks: run `python code/upper_bound.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import math
    from payoff import max_call_two_assets_price
    from train import get_networks
    from lower_bound import lower_bound

    r, delta, sigma, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
    d, s0 = 2, 100.0
    nets = get_networks(d, s0, r, delta, sigma, T, N, K, seed=0)

    # Check 1: at date N-1 = 8 the only continuation is to stop at N = 9,
    # so C_8 = discounted European max-call with 1/3 year left (closed form).
    z = simulate_paths(4, d=d, s0=s0, r=r, delta=delta, sigma=sigma,
                       T=T, N=N, seed=2_000_000_011)
    C = continuation_values(nets, z, r, delta, sigma, T, N, K, 16_384,
                            seed=3_000_000_000)
    t8 = (N - 1) * T / N
    print("Check 1  C_8 by nested simulation versus closed form")
    for k in range(4):
        x1, x2 = z[k, N - 1].tolist()
        exact = math.exp(-r * t8) * max_call_two_assets_price(
            x1, x2, K, r, delta, delta, sigma, sigma, 0.0, T - t8)
        print(f"   z_8 = ({x1:6.2f}, {x2:6.2f})   nested MC = {C[k, N - 1]:7.3f}"
              f"   closed form = {exact:7.3f}")

    # Upper bound with the paper's sizes K_U = 1,024 and J = 16,384
    t0 = time.time()
    res = upper_bound(nets, d, s0, r, delta, sigma, T, N, K)
    t_U = time.time() - t0

    # Check 2: C_0 should equal the lower bound (all paths start at x0)
    print(f"\nCheck 2  average C_0 = {res['C'][:, 0].mean():.3f}"
          f"   lower bound about 13.885")

    # Check 3: the luck M averages to zero on every date
    M = res["M"]
    worst = max(abs(M[:, n].mean().item()) / (M[:, n].std().item()
                / math.sqrt(M.shape[0])) for n in range(1, N + 1))
    print("Check 3  average luck M_n per date: "
          + ", ".join(f"{M[:, n].mean():+.2f}" for n in range(1, N + 1)))
    print(f"         largest |mean| / se = {worst:.2f}   (below about 3 means"
          f" consistent with zero)")

    # Check 4: pure hindsight (no luck subtracted) is a much looser bound
    hindsight = res["g"].double().max(dim=1).values.mean().item()
    print(f"Check 4  hindsight max g = {hindsight:.3f}"
          f"   with luck subtracted U = {res['U']:.3f}")

    # Lower bound and confidence interval, in the format of Table 1
    t0 = time.time()
    lb = lower_bound(nets, d, s0, r, delta, sigma, T, N, K)
    t_L = time.time() - t0
    lo, hi = confidence_interval(lb["L"], lb["se"], res["U"], res["se"])
    point = 0.5 * (lb["L"] + res["U"])
    print(f"\nResult   L = {lb['L']:.3f} (se {lb['se']:.4f}, {t_L:.1f}s)"
          f"   U = {res['U']:.3f} (se {res['se']:.4f}, {t_U:.1f}s)")
    print(f"         point estimate (L+U)/2 = {point:.3f}"
          f"   95% CI = [{lo:.3f}, {hi:.3f}]")
    print("Paper    L = 13.895   U = 13.903   point = 13.899"
          "   95% CI = [13.880, 13.906]   literature 13.902")
