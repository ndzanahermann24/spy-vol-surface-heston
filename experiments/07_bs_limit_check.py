"""Experiment 07 - Sanity check of the Heston QE barrier machinery in the Black-Scholes limit.

With a negligible volatility of variance (sigma_v = 0.02) and v0 = theta = sigma^2, Heston collapses to
Black-Scholes with constant volatility sigma. The QE simulator must then reproduce the Black-Scholes barrier
discounts (same monitoring dates). This validates the 'minimum of the path' part of the simulator against an
independent reference, which the plain-call check of the notebook does not cover.
"""
import time

import numpy as np
from common import Q, R, SPOT, T1

from src.black_scholes import bs_call_price, bs_down_and_out_call
from src.monte_carlo import simulate_GBM, simulate_heston_QE

K, T = SPOT, T1
disc = np.exp(-R * T)
sig = 0.137642
N_STEPS, N_PATHS = 800, 300_000
t0 = time.time()
mH, SH = simulate_heston_QE(SPOT, sig**2, 2.0, sig**2, 0.02, -0.5, R, Q, T, N_STEPS, N_PATHS, seed=11)
mB, SB = simulate_GBM(SPOT, sig, R, Q, T, N_STEPS, N_PATHS, seed=12)
print(f"plain call: Heston-QE (sigma_v = 0.02) = {(disc * np.maximum(SH - K, 0)).mean():.3f} | "
      f"BS Monte Carlo = {(disc * np.maximum(SB - K, 0)).mean():.3f} | BS closed form = {bs_call_price(SPOT, K, T, R, sig, Q):.3f}"
      f"   [{time.time() - t0:.0f}s]\n")
print(f"Barrier discount ({N_STEPS} monitoring dates, {N_PATHS:,} paths each)")
print(f"{'barrier':>8} | {'Heston-QE (sigma_v=0.02)':>26} | {'BS Monte Carlo':>20} | {'BS exact (continuous)':>21}")
for p in [0.90, 0.95, 0.97, 0.99]:
    H = SPOT * p
    dH = disc * np.maximum(SH - K, 0) * (mH <= H)
    dB = disc * np.maximum(SB - K, 0) * (mB <= H)
    exact = bs_call_price(SPOT, K, T, R, sig, Q) - bs_down_and_out_call(SPOT, K, H, T, R, sig, Q)
    print(f"{p:>8.0%} | {dH.mean():>10.4f} +/- {1.96 * dH.std() / np.sqrt(N_PATHS):.4f} | "
          f"{dB.mean():>8.4f} +/- {1.96 * dB.std() / np.sqrt(N_PATHS):.4f} | {exact:>21.4f}")
