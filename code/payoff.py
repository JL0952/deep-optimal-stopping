"""
payoff.py -- Reward function g(n, x) of the Bermudan max-call option.

From Section 4.1 (page 14) of Becker, Cheridito and Jentzen (2019):
    g(n, x) = exp(-r * t_n) * ( max_i x_i - K )^+

The discount factor exp(-r * t_n) is included, so the option price is simply
sup_tau E[ g(tau, X_tau) ].
"""

import math

import torch

from simulate import simulate_paths


def max_call_payoff(x, t, K, r):
    """
    Discounted max-call payoff at time t.

    Parameters
    ----------
    x : tensor of shape (..., d), asset prices
    t : time in years (float or tensor broadcastable to x.shape[:-1])
    K : strike
    r : risk-free rate

    Returns
    -------
    Tensor of shape x.shape[:-1].
    """
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    intrinsic = torch.clamp(x.max(dim=-1).values - K, min=0.0)
    return torch.exp(-r * t) * intrinsic


def payoff_matrix(paths, K, r, T, N):
    """
    Discounted payoff on every path at every exercise date.

    Parameters
    ----------
    paths : tensor of shape (n_paths, N + 1, d) from simulate_paths

    Returns
    -------
    Tensor of shape (n_paths, N + 1); entry [k, n] = g(n, X_n) on path k.
    """
    t_grid = torch.linspace(0.0, T, N + 1, dtype=paths.dtype, device=paths.device)
    return max_call_payoff(paths, t_grid, K, r)


def bs_call_price(s0, K, r, delta, sigma, T):
    """Black-Scholes price of a European call on one asset with dividend yield."""
    def Phi(z):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    d1 = (math.log(s0 / K) + (r - delta + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return s0 * math.exp(-delta * T) * Phi(d1) - K * math.exp(-r * T) * Phi(d2)


def mc_mean_and_se(values):
    """Monte Carlo mean and standard error of a 1-D tensor."""
    values = values.double()
    return values.mean().item(), (values.std() / math.sqrt(values.numel())).item()


# ---------------------------------------------------------------------------
# Self-checks: run `python code/payoff.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    r, delta, sigma, T, N, K = 0.05, 0.10, 0.20, 3.0, 9, 100.0
    n_paths = 1_000_000

    # Check 1: hand-computed example from the guided reading.
    # Prices (90, 130, 105) at t = 0 with K = 100 -> payoff 30.
    x = torch.tensor([90.0, 130.0, 105.0])
    print(f"Check 1  g(0, (90,130,105)) = {max_call_payoff(x, 0.0, K, r):.2f}"
          f"   expected 30.00")

    # Check 2: with d = 1, exercising only at maturity is a European call,
    # which has a closed-form Black-Scholes price.
    paths = simulate_paths(n_paths, d=1, s0=100.0, r=r, delta=delta,
                           sigma=sigma, T=T, N=N, seed=0)
    g = payoff_matrix(paths, K, r, T, N)
    mc, se = mc_mean_and_se(g[:, -1])
    exact = bs_call_price(100.0, K, r, delta, sigma, T)
    print(f"Check 2  d=1 European call   MC = {mc:.3f} (se {se:.3f})"
          f"   Black-Scholes = {exact:.3f}")

    # Check 3: European max-call on d = 2 assets (exercise only at T).
    # It must be cheaper than the Bermudan price 13.902 from Table 1,
    # because the Bermudan holder can also choose to wait until T.
    paths = simulate_paths(n_paths, d=2, s0=100.0, r=r, delta=delta,
                           sigma=sigma, T=T, N=N, seed=1)
    g = payoff_matrix(paths, K, r, T, N)
    mc, se = mc_mean_and_se(g[:, -1])
    print(f"Check 3  d=2 European max-call   MC = {mc:.3f} (se {se:.3f})"
          f"   Bermudan (Table 1) = 13.902")
    print(f"         early-exercise premium is about {13.902 - mc:.2f}")
