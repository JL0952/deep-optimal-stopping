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


def bivariate_normal_cdf(a, b, rho, n_grid=200_001):
    """
    P(Z1 <= a, Z2 <= b) for standard normals with correlation rho, |rho| < 1.

    Uses M(a, b; rho) = integral_{-inf}^{a} phi(x) * Phi((b - rho x) / sqrt(1 - rho^2)) dx,
    evaluated with the trapezoidal rule on [-12, a].
    """
    lo = -12.0
    if a <= lo:
        return 0.0
    x = torch.linspace(lo, a, n_grid, dtype=torch.float64)
    phi = torch.exp(-0.5 * x ** 2) / math.sqrt(2.0 * math.pi)
    z = (b - rho * x) / math.sqrt(1.0 - rho ** 2)
    Phi = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return torch.trapezoid(phi * Phi, x).item()


def max_call_two_assets_price(s1, s2, K, r, delta1, delta2,
                              sigma1, sigma2, rho, T):
    """
    Closed-form price of a European call on the maximum of two assets
    (Stulz 1982; Johnson 1987), with continuous dividend yields.
    """
    def Phi(z):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    sqT = math.sqrt(T)
    sig = math.sqrt(sigma1 ** 2 + sigma2 ** 2 - 2.0 * rho * sigma1 * sigma2)
    rho1 = (sigma1 - rho * sigma2) / sig
    rho2 = (sigma2 - rho * sigma1) / sig
    b1, b2 = r - delta1, r - delta2

    d = (math.log(s1 / s2) + (b1 - b2 + 0.5 * sig ** 2) * T) / (sig * sqT)
    y1 = (math.log(s1 / K) + (b1 + 0.5 * sigma1 ** 2) * T) / (sigma1 * sqT)
    y2 = (math.log(s2 / K) + (b2 + 0.5 * sigma2 ** 2) * T) / (sigma2 * sqT)

    term1 = s1 * math.exp(-delta1 * T) * bivariate_normal_cdf(y1, d, rho1)
    term2 = s2 * math.exp(-delta2 * T) * bivariate_normal_cdf(y2, -d + sig * sqT, rho2)
    both_below = bivariate_normal_cdf(-y1 + sigma1 * sqT, -y2 + sigma2 * sqT, rho)
    term3 = K * math.exp(-r * T) * (1.0 - both_below)
    return term1 + term2 - term3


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
    # (a) The MC price must match the closed form of Stulz (1982).
    # (b) It must be cheaper than the Bermudan price 13.902 from Table 1,
    #     because the Bermudan holder can also choose to wait until T.
    paths = simulate_paths(n_paths, d=2, s0=100.0, r=r, delta=delta,
                           sigma=sigma, T=T, N=N, seed=1)
    g = payoff_matrix(paths, K, r, T, N)
    mc, se = mc_mean_and_se(g[:, -1])
    exact = max_call_two_assets_price(100.0, 100.0, K, r, delta, delta,
                                      sigma, sigma, 0.0, T)
    print(f"Check 3  d=2 European max-call   MC = {mc:.3f} (se {se:.3f})"
          f"   closed form (Stulz) = {exact:.3f}")
    print(f"         Bermudan (Table 1) = 13.902, must be larger")
    print(f"         early-exercise premium is about {13.902 - mc:.2f}")
