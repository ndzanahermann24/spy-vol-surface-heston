"""Path simulation for Heston (Andersen's Quadratic-Exponential scheme) and for Black-Scholes (exact GBM).

Both simulators return (min_S, S_T): the minimum of the simulated path (monitored at the simulation dates)
and the terminal price of every path, which is what a down-and-out barrier option needs.
"""
import numpy as np


def simulate_heston_QE(S0, v0, kappa, theta, sigma_v, rho, r, q, T, n_steps, n_paths, seed=0, psi_c=1.5):
    """Simulate Heston paths with the QE scheme of Andersen (2008).

    Variance step. Given v_t, the exact conditional mean m and variance s^2 of v_{t+dt} are known (CIR
    process). With psi = s^2 / m^2:
      * psi <= psi_c : v_{t+dt} = a (b + Z)^2, Z ~ N(0,1), a and b chosen to match m and s^2 (always >= 0);
      * psi >  psi_c : v_{t+dt} = 0 with probability p, else exponential tail, p and beta chosen to match
                       m and s^2 (point mass at zero: the variance may touch 0 when Feller is violated).
    Log-price step. int v dt is approximated by a weighted combination of v_t and v_{t+dt}
    (central weights gamma1 = gamma2 = 1/2); the correlation rho is absorbed in the drift terms K0..K2, so
    the price shock Z_S is drawn independently of the variance shock. No martingale correction (QE-M) is applied.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    lnS = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, v0)
    min_S = np.full(n_paths, S0)

    ekt = np.exp(-kappa * dt)
    gamma1 = gamma2 = 0.5
    K0 = -rho * kappa * theta / sigma_v * dt
    K1 = gamma1 * dt * (kappa * rho / sigma_v - 0.5) - rho / sigma_v
    K2 = gamma2 * dt * (kappa * rho / sigma_v - 0.5) + rho / sigma_v
    K3 = gamma1 * dt * (1 - rho**2)
    K4 = gamma2 * dt * (1 - rho**2)

    for _ in range(n_steps):
        m = theta + (v - theta) * ekt
        s2 = (v * sigma_v**2 * ekt / kappa) * (1 - ekt) + theta * sigma_v**2 / (2 * kappa) * (1 - ekt) ** 2
        s2 = np.maximum(s2, 1e-12)
        psi = s2 / np.maximum(m, 1e-12) ** 2

        v_next = np.empty(n_paths)
        low = psi <= psi_c
        if np.any(low):
            psi_l, m_l = psi[low], m[low]
            b2 = 2 / psi_l - 1 + np.sqrt(2 / psi_l) * np.sqrt(np.maximum(2 / psi_l - 1, 0))
            a = m_l / (1 + b2)
            Z = rng.standard_normal(low.sum())
            v_next[low] = a * (np.sqrt(b2) + Z) ** 2

        high = ~low
        if np.any(high):
            psi_h, m_h = psi[high], m[high]
            p_ = (psi_h - 1) / (psi_h + 1)
            beta = (1 - p_) / np.maximum(m_h, 1e-12)
            U = rng.random(high.sum())
            v_next[high] = np.where(U <= p_, 0.0,
                                    np.log((1 - p_) / np.maximum(1 - U, 1e-12)) / np.maximum(beta, 1e-12))

        Z_S = rng.standard_normal(n_paths)
        lnS = lnS + (r - q) * dt + K0 + K1 * v + K2 * v_next + np.sqrt(np.maximum(K3 * v + K4 * v_next, 0)) * Z_S
        v = v_next
        min_S = np.minimum(min_S, np.exp(lnS))

    return min_S, np.exp(lnS)


def simulate_heston_euler(S0, v0, kappa, theta, sigma_v, rho, r, q, T, n_steps, n_paths, seed=0):
    """Full-truncation Euler scheme for Heston (kept as the naive benchmark that QE improves on).

    v is replaced by max(v, 0) wherever it is used, and floored at 0 after every step. Biased when the
    Feller condition 2 kappa theta >= sigma_v^2 is violated (see experiments/01_euler_vs_qe.py).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.full(n_paths, S0)
    v = np.full(n_paths, v0)
    min_S = np.full(n_paths, S0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)
        v_pos = np.maximum(v, 0.0)
        S = S * np.exp((r - q - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1)
        v = np.maximum(v + kappa * (theta - v_pos) * dt + sigma_v * np.sqrt(v_pos * dt) * z2, 0.0)
        min_S = np.minimum(min_S, S)
    return min_S, S


def simulate_GBM(S0, sigma, r, q, T, n_steps, n_paths, seed=0):
    """Exact simulation of geometric Brownian motion (Black-Scholes) on a grid of n_steps dates."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    lnS = np.full(n_paths, np.log(S0))
    min_S = np.full(n_paths, S0)
    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        lnS = lnS + (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        min_S = np.minimum(min_S, np.exp(lnS))
    return min_S, np.exp(lnS)
