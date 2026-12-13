"""Experiment 06 - Why least_squares (Trust Region Reflective) for Heston, and what the SVI optimiser needs.

A. Heston calibration on the smoothed smile, same starting point: TRF versus L-BFGS-B (default settings)
   versus L-BFGS-B with the safeguards used for SVI (loss x 1e6, tight tolerances).
B. SVI calibration on noisy synthetic data: the project's L-BFGS-B versus least_squares with default settings.
"""
import time

import numpy as np
from common import Q, R, SPOT, SVI1, T1, smoothed_smile
from scipy.optimize import least_squares, minimize

from src.heston import PARAM_BOUNDS, PARAM_NAMES, heston_call_prices_fast
from src.svi import calibrate_svi, svi_total_variance

# ------------------------------------------------------------------ A. Heston
strikes, ivs, prices, vegas = smoothed_smile()
v_atm = ivs[np.argmin(np.abs(strikes / SPOT - 1))] ** 2
lower = np.array([PARAM_BOUNDS[n][0] for n in PARAM_NAMES])
upper = np.array([PARAM_BOUNDS[n][1] for n in PARAM_NAMES])
calls = [0]


def resid(x):
    calls[0] += 1
    return (heston_call_prices_fast(strikes, SPOT, *x, R, Q, T1) - prices) / vegas


def cost(x):
    return 0.5 * np.sum(resid(x) ** 2)


x0 = np.array([v_atm, 2.0, v_atm, 0.5, -0.7])
print("A. Heston calibration, same starting point (pricer calls include finite-difference gradient evaluations)")
print(f"{'method':<46} {'RMSE':>7} {'cost':>12} {'pricer calls':>13} {'time':>7}  stop reason / kappa")

calls[0] = 0; t0 = time.time()
A = least_squares(resid, x0, bounds=(lower, upper), x_scale="jac", max_nfev=100)
print(f"{'least_squares TRF (project)':<46} {np.sqrt(np.mean(A.fun ** 2)) * 100:>7.3f} {A.cost:>12.6e} {calls[0]:>13} {time.time() - t0:>6.1f}s  {A.message} | kappa={A.x[1]:.2f}", flush=True)

calls[0] = 0; t0 = time.time()
B = minimize(cost, x0, bounds=list(zip(lower, upper)), method="L-BFGS-B")
print(f"{'L-BFGS-B, default settings':<46} {np.sqrt(2 * B.fun / len(strikes)) * 100:>7.3f} {B.fun:>12.6e} {calls[0]:>13} {time.time() - t0:>6.1f}s  {B.message} | kappa={B.x[1]:.2f}", flush=True)

calls[0] = 0; t0 = time.time()
C = minimize(lambda x: 1e6 * cost(x), x0, bounds=list(zip(lower, upper)), method="L-BFGS-B",
             options={"maxiter": 300, "ftol": 1e-18, "gtol": 1e-14})
print(f"{'L-BFGS-B, loss x 1e6 + tight tolerances':<46} {np.sqrt(2 * C.fun / 1e6 / len(strikes)) * 100:>7.3f} {C.fun / 1e6:>12.6e} {calls[0]:>13} {time.time() - t0:>6.1f}s  {C.message} | kappa={C.x[1]:.2f}", flush=True)

# ------------------------------------------------------------------ B. SVI
rng = np.random.default_rng(11)
k = np.linspace(-0.1067, 0.0900, 147)
vol = np.sqrt(svi_total_variance(k, SVI1["a"], SVI1["b"], SVI1["rho"], SVI1["m"], SVI1["sigma"]) / T1) + rng.normal(0, 0.002, k.size)
w = vol ** 2 * T1
a0 = max(w.min(), 1e-4)
b0 = (w.max() - w.min()) / (k.max() - k.min())
x0s = np.array([a0, b0, -0.5, k[np.argmin(w)], 0.05])
lo = [0, 1e-6, -0.999, k.min() - 0.5, 1e-4]
up = [w.max() * 2, 5, 0.999, k.max() + 0.5, 2]
nev = [0]


def resid_svi(x):
    nev[0] += 1
    return svi_total_variance(k, *x) - w


print("\nB. SVI calibration on noisy synthetic data (SVI of maturity 1 + 0.2 vol point of noise)")
P, res_l = calibrate_svi(k, w)
print(f"L-BFGS-B (project: loss x 1e6, tight tolerances): cost {0.5 * np.sum(resid_svi(P) ** 2):.6e} | "
      f"{res_l.nit} iterations, {res_l.nfev} loss evaluations | '{res_l.message}' | params {np.round(P, 5)}")
nev[0] = 0
S1 = least_squares(resid_svi, x0s, bounds=(lo, up))
print(f"least_squares TRF, default settings              : cost {S1.cost:.6e} | {nev[0]} residual evaluations | status {S1.status} | params {np.round(S1.x, 5)}")
