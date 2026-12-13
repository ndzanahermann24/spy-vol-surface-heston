"""Heston (1993) stochastic volatility model: semi-closed-form pricing and calibration.

Dynamics under the risk-neutral measure
    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW^S_t
    dv_t = kappa (theta - v_t) dt + sigma_v sqrt(v_t) dW^v_t,        d<W^S, W^v>_t = rho dt

Parameters (named as in the code)
    v0       initial variance                      kappa    speed of mean reversion of the variance
    theta    long-run variance                     sigma_v  volatility of the variance
    rho      spot / variance correlation

Pricing: C = S e^{-qT} P1 - K e^{-rT} P2 with P_j obtained by Gil-Pelaez inversion of the characteristic
function of ln S_T. The characteristic function uses the numerically stable formulation of Albrecher,
Mayer, Schoutens and Tistaert (2007), "The little Heston trap".
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares


# ----------------------------------------------------------------------
# 1. Characteristic function of ln(S_T)
# ----------------------------------------------------------------------
def heston_char_func(u, S0, v0, kappa, theta, sigma_v, rho, r, q, T):
    """phi(u) = E[exp(i u ln S_T)] under Heston (stable 'little trap' formulation)."""
    x0 = np.log(S0)
    d = np.sqrt((rho * sigma_v * 1j * u - kappa) ** 2 + sigma_v**2 * (1j * u + u**2))
    g = (kappa - rho * sigma_v * 1j * u - d) / (kappa - rho * sigma_v * 1j * u + d)
    exp_dT = np.exp(-d * T)
    C = (1j * u * (r - q) * T
         + (kappa * theta / sigma_v**2)
         * ((kappa - rho * sigma_v * 1j * u - d) * T - 2 * np.log((1 - g * exp_dT) / (1 - g))))
    D = ((kappa - rho * sigma_v * 1j * u - d) / sigma_v**2) * ((1 - exp_dT) / (1 - g * exp_dT))
    return np.exp(C + D * v0 + 1j * u * x0)


# ----------------------------------------------------------------------
# 2. Reference pricer (slow but accurate): one strike at a time, adaptive quadrature to infinity
# ----------------------------------------------------------------------
def _heston_prob(K, S0, v0, kappa, theta, sigma_v, rho, r, q, T, j):
    """P_j = 1/2 + (1/pi) int_0^inf Re[ e^{-iu ln K} phi_j(u) / (i u) ] du  (Gil-Pelaez).

    phi_2 = phi (risk-neutral probability of S_T > K);  phi_1(u) = phi(u - i) / F with F = E[S_T] = phi(-i).
    """
    logK = np.log(K)
    forward = S0 * np.exp((r - q) * T)

    def integrand(u):
        if j == 1:
            phi_shift = heston_char_func(u - 1j, S0, v0, kappa, theta, sigma_v, rho, r, q, T)
            value = np.exp(-1j * u * logK) * phi_shift / (1j * u * forward)
        else:
            phi = heston_char_func(u, S0, v0, kappa, theta, sigma_v, rho, r, q, T)
            value = np.exp(-1j * u * logK) * phi / (1j * u)
        return np.real(value)

    integral, _ = quad(integrand, 1e-8, np.inf, limit=500)
    return 0.5 + integral / np.pi


def heston_call_price(K, S0, v0, kappa, theta, sigma_v, rho, r, q, T):
    """Heston price of a European call (reference implementation, one strike)."""
    P1 = _heston_prob(K, S0, v0, kappa, theta, sigma_v, rho, r, q, T, j=1)
    P2 = _heston_prob(K, S0, v0, kappa, theta, sigma_v, rho, r, q, T, j=2)
    return S0 * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2


def heston_call_delta(K, S0, v0, kappa, theta, sigma_v, rho, r, q, T):
    """Delta = dC/dS0 at FIXED initial variance v0, equal to e^{-qT} P1.

    Because the Heston dynamics are scale invariant in S, C(S0, K) = S0 c(K / S0) and the delta equals
    e^{-qT} P1. Note that the variance is held fixed when the spot is bumped (see README, section on Delta).
    """
    return np.exp(-q * T) * _heston_prob(K, S0, v0, kappa, theta, sigma_v, rho, r, q, T, j=1)


# ----------------------------------------------------------------------
# 3. Fast pricer: all strikes at once (vectorised Gauss-Legendre quadrature)
# ----------------------------------------------------------------------
def heston_call_prices_fast(strikes, S0, v0, kappa, theta, sigma_v, rho, r, q, T,
                            n_nodes=800, u_max=1000.0):
    """Heston call prices for an array of strikes, using Gauss-Legendre quadrature on [0, u_max].

    The characteristic function is evaluated once on the quadrature nodes and reused for all strikes,
    which makes calibration (thousands of pricings of ~150 strikes) tractable.
    """
    strikes = np.asarray(strikes, dtype=float)

    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u = 0.5 * u_max * (x + 1.0)
    wu = 0.5 * u_max * w
    forward = S0 * np.exp((r - q) * T)

    phi2 = heston_char_func(u, S0, v0, kappa, theta, sigma_v, rho, r, q, T)
    phi1 = heston_char_func(u - 1j, S0, v0, kappa, theta, sigma_v, rho, r, q, T)

    U = u[:, None]
    logK = np.log(strikes)[None, :]
    osc = np.exp(-1j * U * logK)

    f2 = np.real(osc * phi2[:, None] / (1j * U))
    f1 = np.real(osc * phi1[:, None] / (1j * U * forward))

    P2 = 0.5 + (wu[:, None] * f2).sum(axis=0) / np.pi
    P1 = 0.5 + (wu[:, None] * f1).sum(axis=0) / np.pi
    return S0 * np.exp(-q * T) * P1 - strikes * np.exp(-r * T) * P2


# ----------------------------------------------------------------------
# 4. Calibration
# ----------------------------------------------------------------------
PARAM_NAMES = ["v0", "kappa", "theta", "sigma_v", "rho"]
PARAM_BOUNDS = {
    "v0":      (1e-4, 1.0),
    "kappa":   (0.05, 20.0),
    "theta":   (1e-4, 1.0),
    "sigma_v": (0.05, 3.0),
    "rho":     (-0.999, 0.999),
}


def calibrate_heston(strikes, market_prices, vegas, S0, r, q, T, starts):
    """Calibrate the 5 Heston parameters on call prices of ONE maturity.

    Objective: sum_i e_i^2 with e_i = (C_model_i - C_market_i) / Vega_i. Dividing by the Black-Scholes Vega
    (evaluated at the market implied vol) turns price errors into approximate implied-vol errors.
    Solver: scipy least_squares (Trust Region Reflective, bounds), run from every start in `starts`;
    the best solution is kept.

    Returns (params dict, vega-weighted RMSE in volatility points, scipy result).
    """
    strikes = np.asarray(strikes, dtype=float)
    market_prices = np.asarray(market_prices, dtype=float)
    vegas = np.asarray(vegas, dtype=float)

    lower = [PARAM_BOUNDS[n][0] for n in PARAM_NAMES]
    upper = [PARAM_BOUNDS[n][1] for n in PARAM_NAMES]

    def residuals(x):
        p = dict(zip(PARAM_NAMES, x))
        model = heston_call_prices_fast(strikes, S0, p["v0"], p["kappa"], p["theta"],
                                        p["sigma_v"], p["rho"], r, q, T)
        return (model - market_prices) / vegas

    best = None
    for start in starts:
        x0 = [start[n] for n in PARAM_NAMES]
        res = least_squares(residuals, x0, bounds=(lower, upper), x_scale="jac", max_nfev=100)
        if best is None or res.cost < best.cost:
            best = res

    params = dict(zip(PARAM_NAMES, best.x))
    rmse_vol_pts = np.sqrt(np.mean(best.fun ** 2)) * 100
    return params, rmse_vol_pts, best


def parameters_at_bounds(params, rtol=1e-3):
    """Names of the calibrated parameters sitting on a bound (a symptom of an ill-posed problem)."""
    out = []
    for n in PARAM_NAMES:
        lo, hi = PARAM_BOUNDS[n]
        if np.isclose(params[n], lo, rtol=rtol) or np.isclose(params[n], hi, rtol=rtol):
            out.append(n)
    return out


def calibrate_heston_multi(blocks, S0, r, q, starts, n_nodes=800, u_max=1000.0):
    """Joint calibration on several maturities: ONE parameter set for all of them.

    blocks: list of dicts, one per maturity: {"T": years, "strikes": array, "prices": array, "vegas": array}
    The residual vectors of all maturities are concatenated, so a maturity weighs in proportion to its
    number of options.
    Returns (params, global RMSE, list of per-maturity RMSE, scipy result), RMSEs in volatility points.
    """
    blocks = [{"T": b["T"],
               "strikes": np.asarray(b["strikes"], dtype=float),
               "prices": np.asarray(b["prices"], dtype=float),
               "vegas": np.asarray(b["vegas"], dtype=float)} for b in blocks]

    lower = [PARAM_BOUNDS[n][0] for n in PARAM_NAMES]
    upper = [PARAM_BOUNDS[n][1] for n in PARAM_NAMES]

    def residuals(x):
        p = dict(zip(PARAM_NAMES, x))
        parts = []
        for blk in blocks:
            model = heston_call_prices_fast(blk["strikes"], S0, p["v0"], p["kappa"], p["theta"],
                                            p["sigma_v"], p["rho"], r, q, blk["T"],
                                            n_nodes=n_nodes, u_max=u_max)
            parts.append((model - blk["prices"]) / blk["vegas"])
        return np.concatenate(parts)

    best = None
    for start in starts:
        x0 = [start[n] for n in PARAM_NAMES]
        res = least_squares(residuals, x0, bounds=(lower, upper), x_scale="jac", max_nfev=100)
        if best is None or res.cost < best.cost:
            best = res

    params = dict(zip(PARAM_NAMES, best.x))
    sizes = [len(b["strikes"]) for b in blocks]
    pieces = np.split(best.fun, np.cumsum(sizes)[:-1])
    rmse_per_maturity = [float(np.sqrt(np.mean(m_ ** 2)) * 100) for m_ in pieces]
    rmse_global = float(np.sqrt(np.mean(best.fun ** 2)) * 100)
    return params, rmse_global, rmse_per_maturity, best
