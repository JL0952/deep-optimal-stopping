"""
simulate.py -- Simulate price paths of d assets under a multi-dimensional
Black-Scholes model.

Implements equation (20) on page 13 of Becker, Cheridito and Jentzen (2019):
    S_t^i = s0^i * exp( (r - delta_i - sigma_i^2 / 2) * t + sigma_i * W_t^i )

Prices are only recorded on the exercise dates t_n = n * T / N, n = 0, ..., N,
so the output is the sequence of states X_0, X_1, ..., X_N.
"""

import math

import torch


def simulate_paths(n_paths, d, s0, r, delta, sigma, T, N,
                   rho=0.0, seed=None, device="cpu", dtype=torch.float32):
    """
    Simulate asset price paths on the exercise grid.

    Parameters
    ----------
    n_paths : number of simulated paths
    d       : number of assets
    s0      : initial price, scalar (same for all assets) or length-d list
    r       : risk-free rate
    delta   : dividend yield, scalar or length-d list
    sigma   : volatility, scalar or length-d list (Table 2 uses a list)
    T       : maturity in years
    N       : number of time steps; exercise dates are t_0 = 0, ..., t_N = T
    rho     : constant pairwise correlation between assets (0 in Tables 1-2)
    seed    : random seed for reproducibility

    Returns
    -------
    Tensor of shape (n_paths, N + 1, d).
    paths[k, n, i] = price of asset i at exercise date n on path k.
    """
    # Broadcast scalar inputs to length-d vectors
    s0 = torch.as_tensor(s0, dtype=dtype, device=device).expand(d)
    delta = torch.as_tensor(delta, dtype=dtype, device=device).expand(d)
    sigma = torch.as_tensor(sigma, dtype=dtype, device=device).expand(d)

    dt = T / N  # time between consecutive exercise dates

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    # Step 1: independent standard normals, shape (n_paths, N, d)
    Z = torch.randn(n_paths, N, d, generator=gen, device=device, dtype=dtype)

    # Step 2: introduce correlation via Cholesky factor L of the correlation
    # matrix C (ones on the diagonal, rho elsewhere), C = L L^T
    if rho != 0.0:
        C = torch.full((d, d), rho, dtype=dtype, device=device)
        C.fill_diagonal_(1.0)
        L = torch.linalg.cholesky(C)
        Z = Z @ L.T

    # Step 3: Brownian increments dW = sqrt(dt) * Z
    dW = math.sqrt(dt) * Z

    # Step 4: log-return over each step = (r - delta - sigma^2/2) dt + sigma dW
    log_increments = (r - delta - 0.5 * sigma ** 2) * dt + sigma * dW

    # Step 5: cumulative sum gives log(S_t / s0); prepend zeros for t_0
    log_paths = torch.cumsum(log_increments, dim=1)
    zeros = torch.zeros(n_paths, 1, d, device=device, dtype=dtype)
    log_paths = torch.cat([zeros, log_paths], dim=1)

    # Step 6: back to price levels
    return s0 * torch.exp(log_paths)


# ---------------------------------------------------------------------------
# Self-checks: run `python code/simulate.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Parameters of Table 1 in the paper
    r, delta, sigma, T, N, s0 = 0.05, 0.10, 0.20, 3.0, 9, 100.0

    # Check 1: output shape
    paths = simulate_paths(n_paths=100_000, d=2, s0=s0, r=r, delta=delta,
                           sigma=sigma, T=T, N=N, seed=0)
    print("Check 1  shape:", tuple(paths.shape), " expected (100000, 10, 2)")

    # Check 2: E[S_T] = s0 * exp((r - delta) T)
    theory = s0 * math.exp((r - delta) * T)
    print(f"Check 2  mean terminal price: {paths[:, -1, :].mean():.2f}"
          f"   theory: {theory:.2f}")

    # Check 3: all paths start at s0
    print("Check 3  all start at s0:", bool(torch.all(paths[:, 0, :] == s0)))

    # Check 4: with rho = 0.5, sample correlation of log-returns is about 0.5
    p = simulate_paths(n_paths=100_000, d=2, s0=s0, r=r, delta=delta,
                       sigma=sigma, T=T, N=N, rho=0.5, seed=1)
    lr = torch.log(p[:, -1, :] / s0)
    corr = torch.corrcoef(lr.T)[0, 1]
    print(f"Check 4  sample correlation with rho=0.5: {corr:.3f}"
          f"   expected about 0.5")

    # Print one sample path
    print("\nSample path 0 (10 exercise dates x 2 assets):")
    for n in range(N + 1):
        a, b = paths[0, n].tolist()
        print(f"  n = {n}   asset 1 = {a:7.2f}   asset 2 = {b:7.2f}")
