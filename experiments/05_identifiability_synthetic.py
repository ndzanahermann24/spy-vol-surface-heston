"""Experiment 05 - How many maturities are needed to recover the Heston parameters? (synthetic market)

A market is generated from KNOWN Heston parameters, 0.1 vol point of Gaussian noise is added to the implied
vols, and the parameters are re-calibrated jointly on 1, 2 and 4 maturities (3 noise draws each).
If the data really follow Heston, this shows what the maturities alone can identify.
"""
import time

import numpy as np
from common import Q, R, SPOT

from src.black_scholes import bs_call_price, bs_vega, implied_vol
from src.heston import calibrate_heston_multi, heston_call_prices_fast

TRUTH = dict(v0=0.015, kappa=3.0, theta=0.03, sigma_v=0.4, rho=-0.75)   # Feller satisfied: 2*3*0.03 = 0.18 >= 0.16
NOISE = 0.001
strikes = SPOT * np.linspace(0.90, 1.10, 25)


def make_blocks(days, seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for d in days:
        T = d / 365
        p_true = heston_call_prices_fast(strikes, SPOT, *TRUTH.values(), R, Q, T)
        iv = np.array([implied_vol(p, SPOT, K, T, R, Q) for p, K in zip(p_true, strikes)]) + rng.normal(0, NOISE, strikes.size)
        blocks.append({"T": T, "strikes": strikes, "prices": bs_call_price(SPOT, strikes, T, R, iv, Q),
                       "vegas": bs_vega(SPOT, strikes, T, R, iv, Q)})
    return blocks


starts = [dict(v0=0.0225, kappa=8.0, theta=0.0225, sigma_v=0.5, rho=-0.6),
          dict(v0=0.0225, kappa=1.0, theta=0.03375, sigma_v=1.0, rho=-0.9)]
print(f"True parameters: {TRUTH} | noise = {NOISE * 100:.1f} vol point | 25 strikes per maturity\n")
for label, days in [("1 maturity (32 d)", [32]), ("2 maturities (32, 63 d)", [32, 63]),
                    ("4 maturities (32, 63, 182, 365 d)", [32, 63, 182, 365])]:
    print(label)
    print(f"  {'seed':>4} {'kappa':>7} {'theta':>8} {'v0':>8} {'sigma_v':>8} {'rho':>7} {'RMSE':>6}")
    for seed in (0, 1, 2):
        t0 = time.time()
        p, rmse, _, _ = calibrate_heston_multi(make_blocks(days, seed), SPOT, R, Q, starts, n_nodes=400, u_max=500)
        print(f"  {seed:>4} {p['kappa']:>7.2f} {p['theta']:>8.4f} {p['v0']:>8.4f} {p['sigma_v']:>8.3f} {p['rho']:>7.3f} {rmse:>6.3f}"
              f"   [{time.time() - t0:.0f}s]", flush=True)
    print()
