"""Experiment 12 - Reading the fitted parameters of the notebook (SVI geometry, Heston diagnostics).

Everything here is computed from the parameters printed by the notebook (config/reference_params.json).
"""
import numpy as np
from common import HESTON, HESTON_JOINT, Q, R, SPOT, SVI1, SVI2, T1, T2, heston_args

from src.black_scholes import implied_vol
from src.heston import heston_call_prices_fast
from src.svi import svi_total_variance

print("A. Geometry of the fitted SVI curves")
for name, p, T in (("maturity 1 (32 d)", SVI1, T1), ("maturity 2 (63 d)", SVI2, T2)):
    a, b, rho, m, s = p["a"], p["b"], p["rho"], p["m"], p["sigma"]
    k_star = m - rho * s / np.sqrt(1 - rho**2)
    w_min = a + b * s * np.sqrt(1 - rho**2)
    F_over_S = np.exp((R - Q) * T)
    k_atm = -(R - Q) * T                                         # strike = spot
    print(f"   {name}: right-wing slope b(1+rho) = {b * (1 + rho):.5f} | left-wing slope -b(1-rho) = {-b * (1 - rho):.5f}"
          f" | left/right = {(1 - rho) / (1 + rho):.1f}")
    print(f"      minimum at k* = {k_star:.4f} (K/S = {np.exp(k_star) * F_over_S:.3f}), w_min = {w_min:.6f}"
          f" -> vol {np.sqrt(w_min / T):.2%} | SVI vol at K = S: {np.sqrt(svi_total_variance(k_atm, **{'a': a, 'b': b, 'rho': rho, 'm': m, 'sigma': s}) / T):.2%}")

print("\nB. Heston parameters of the notebook")
for name, p, T in (("single maturity", HESTON, T1), ("joint (maturity 1 shown)", HESTON_JOINT, T1)):
    v0, kappa, theta, sv, rho = heston_args(p)
    mean_var = theta + (v0 - theta) * (1 - np.exp(-kappa * T)) / (kappa * T)
    print(f"   {name}: initial vol {np.sqrt(v0):.2%} | long-run vol {np.sqrt(theta):.2%} | expected average vol over {T * 365:.0f} days {np.sqrt(mean_var):.2%}")
    print(f"      Feller: 2 kappa theta = {2 * kappa * theta:.3f} vs sigma_v^2 = {sv**2:.3f} -> {2 * kappa * theta - sv**2:+.3f}"
          f" | mean-reversion half-life ln2/kappa = {np.log(2) / kappa * 365:.1f} days")

print("\nC. At-the-money implied vol of the single-maturity Heston as sigma_v grows (other parameters fixed)")
v0, kappa, theta, sv0, rho = heston_args(HESTON)
for sv in (0.05, 0.5, 1.0, 1.5, 2.0, sv0):
    price = heston_call_prices_fast([SPOT], SPOT, v0, kappa, theta, sv, rho, R, Q, T1)[0]
    print(f"   sigma_v = {sv:7.5f}: ATM implied vol = {implied_vol(price, SPOT, SPOT, T1, R, Q):.2%}")
