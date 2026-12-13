"""Experiment 10 - Two numerical traps of the SVI calibration, shown on synthetic data.

Synthetic smile: a raw SVI with a NEGATIVE vertical shift a (still admissible because the minimum total variance
a + b sigma sqrt(1 - rho^2) is positive), 147 log-moneyness points in the range of the real data, plus 0.2 vol
point of Gaussian noise.

A. Optimizer scaling. Total variances are of order 1e-3, so squared errors are ~1e-8 and the default stopping rules
   of L-BFGS-B fire too early. The project multiplies the loss by 1e6 and tightens the tolerances.
B. Bound on a. With the bound a >= 0 the optimizer is pinned at a = 0 and the other parameters compensate;
   relaxing it recovers a better fit. (On the real data of the notebook a also sits at exactly 0.00000: the same
   test is worth running there. It has NOT been run on real data.)
"""
import numpy as np
from common import T1
from scipy.optimize import minimize

from src.svi import calibrate_svi, svi_total_variance

T = T1
rng = np.random.default_rng(5)
k = np.linspace(-0.1067, 0.0900, 147)
true = dict(a=-0.0008, b=0.036, rho=-0.80, m=-0.03, sigma=0.06)
vol_market = np.sqrt(svi_total_variance(k, **true) / T) + rng.normal(0, 0.002, k.size)
w = vol_market**2 * T
print("True parameters:", true, "| minimum total variance:",
      round(true["a"] + true["b"] * true["sigma"] * np.sqrt(1 - true["rho"] ** 2), 6), "(> 0)\n")


def calibrate(k, w, a_min=0.0, scaled=True):
    scale = 1e6 if scaled else 1.0

    def loss(p):
        return np.sum((svi_total_variance(k, *p) - w) ** 2) * scale

    x0 = [max(w.min(), 1e-4), (w.max() - w.min()) / (k.max() - k.min()), -0.5, k[np.argmin(w)], 0.05]
    bounds = [(a_min, w.max() * 2), (1e-6, 5), (-0.999, 0.999), (k.min() - 0.5, k.max() + 0.5), (1e-4, 2)]
    opts = {"maxiter": 5000, "ftol": 1e-18, "gtol": 1e-14} if scaled else {}
    return minimize(loss, x0, bounds=bounds, method="L-BFGS-B", options=opts)


def rmse_vol(p):
    return np.sqrt(np.mean((np.sqrt(svi_total_variance(k, *p) / T) - vol_market) ** 2)) * 100


naive = calibrate(k, w, scaled=False)
print("A. Optimizer scaling (parameters a, b, rho, m, sigma)")
print(f"   naive L-BFGS-B (no scaling, default tolerances): {naive.nit} iterations | {naive.message}")
print(f"      parameters {np.round(naive.x, 5)} | RMSE {rmse_vol(naive.x):.3f} vol points  (rho stays near its start, -0.5)")
proj, _ = calibrate_svi(k, w)
print(f"   project (loss x 1e6, tight tolerances)        : parameters {np.round(proj, 5)} | RMSE {rmse_vol(proj):.3f} vol points\n")

print("B. Lower bound on a")
for a_min in (0.0, -0.01):
    res = calibrate(k, w, a_min=a_min)
    a, b, rho, m, s = res.x
    print(f"   a >= {a_min:+.2f}: a = {a:+.5f} | b = {b:.5f} | rho = {rho:+.4f} | m = {m:+.4f} | sigma = {s:.4f}"
          f" | w_min = {a + b * s * np.sqrt(1 - rho**2):.6f} | RMSE {rmse_vol(res.x):.3f} vol points")
print("   (true: a = -0.0008, b = 0.036, rho = -0.80, m = -0.03, sigma = 0.06; noise injected = 0.2 vol point)")
