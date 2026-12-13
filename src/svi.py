"""Raw SVI parametrisation of the total implied variance (Gatheral, 2004) and its calibration.

Variables
---------
k : log-moneyness  ln(K / F), with F = S e^{(r - q) T} the forward
w : total implied variance  sigma_imp^2 * T

Raw SVI:  w(k) = a + b * ( rho (k - m) + sqrt((k - m)^2 + sigma^2) )
a: vertical shift, b: overall slope of the wings, rho in (-1, 1): tilt, m: horizontal shift,
sigma > 0: smoothing of the vertex (NOT a volatility).
Wing slopes: right  b (1 + rho), left  -b (1 - rho).  Minimum: k* = m - rho sigma / sqrt(1 - rho^2),
w_min = a + b sigma sqrt(1 - rho^2).
"""
import numpy as np
from scipy.optimize import minimize


def svi_total_variance(k, a, b, rho, m, sigma):
    """Total variance w(k) of the raw SVI parametrisation."""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def calibrate_svi(k_market, w_market):
    """Least-squares calibration of the 5 raw-SVI parameters on one maturity.

    Returns (params, scipy_result) with params = (a, b, rho, m, sigma).

    Numerical note: total variances are of order 1e-3, so squared errors are of order 1e-8 and the default
    stopping rules of L-BFGS-B declare convergence far too early. The loss is therefore multiplied by 1e6
    and the tolerances are tightened. (The final message 'ABNORMAL' reported by L-BFGS-B at such tolerances
    means that machine precision was reached; the objective value is the same as with other solvers.)
    """
    k_market = np.array(k_market)
    w_market = np.array(w_market)

    def loss(params):
        a, b, rho, m, sigma = params
        return np.sum((svi_total_variance(k_market, a, b, rho, m, sigma) - w_market) ** 2) * 1e6

    a0 = max(w_market.min(), 1e-4)
    b0 = (w_market.max() - w_market.min()) / (k_market.max() - k_market.min())
    x0 = [a0, b0, -0.5, k_market[np.argmin(w_market)], 0.05]
    bounds = [(0, w_market.max() * 2), (1e-6, 5), (-0.999, 0.999),
              (k_market.min() - 0.5, k_market.max() + 0.5), (1e-4, 2)]
    result = minimize(loss, x0, bounds=bounds, method="L-BFGS-B",
                      options={"maxiter": 5000, "ftol": 1e-18, "gtol": 1e-14})
    return result.x, result
