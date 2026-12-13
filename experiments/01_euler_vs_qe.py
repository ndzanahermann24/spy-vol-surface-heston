"""Experiment 01 - Why the naive Euler scheme fails here and the QE scheme does not.

Question: with the calibrated Heston parameters (kappa at its bound, sigma_v ~ 2.4, Feller violated), do
Monte Carlo prices converge to the semi-closed-form price when the time grid is refined?
Reference: heston_call_price (semi-closed form) for an at-the-money call, maturity 1 (32 days).
"""
import time

import numpy as np
from common import (HESTON, Q, R, SPOT, T1, FIG_DIR, heston_args, setup_matplotlib)

from src.heston import heston_call_price
from src.monte_carlo import simulate_heston_QE, simulate_heston_euler

N_PATHS = 200_000
K = SPOT
ref = heston_call_price(K, SPOT, *heston_args(), R, Q, T1)
feller = 2 * HESTON["kappa"] * HESTON["theta"] - HESTON["sigma_v"] ** 2
disc = np.exp(-R * T1)

print(f"Parameters: {HESTON}")
print(f"Feller quantity 2*kappa*theta - sigma_v^2 = {feller:.3f}  (violated if < 0)")
print(f"Mean-reversion half-life ln2/kappa = {np.log(2) / HESTON['kappa'] * 365:.1f} days; maturity = {T1 * 365:.0f} days")
print(f"Semi-closed-form ATM call price = {ref:.4f}\n")

rows = {"Euler (full truncation)": [], "QE (Andersen)": []}
print(f"{'scheme':<24} {'steps':>6} {'MC price':>10} {'95% CI':>8} {'MC - exact':>11} {'time':>6}")
for name, sim, grid in [("Euler (full truncation)", simulate_heston_euler, [50, 100, 300, 800, 2000, 5000]),
                        ("QE (Andersen)", simulate_heston_QE, [20, 50, 100, 200])]:
    for n in grid:
        t0 = time.time()
        _, ST = sim(SPOT, *heston_args(), R, Q, T1, n, N_PATHS, seed=0)
        pay = disc * np.maximum(ST - K, 0)
        price, ci = pay.mean(), 1.96 * pay.std() / np.sqrt(N_PATHS)
        rows[name].append((n, price - ref, ci))
        print(f"{name:<24} {n:>6} {price:>10.4f} {ci:>8.4f} {price - ref:>+11.4f} {time.time() - t0:>5.1f}s", flush=True)

plt = setup_matplotlib()
fig, ax = plt.subplots(figsize=(7, 4.2))
for name, color in [("Euler (full truncation)", "tab:red"), ("QE (Andersen)", "tab:green")]:
    n, gap, ci = map(np.array, zip(*rows[name]))
    ax.errorbar(n, gap, yerr=ci, marker="o", capsize=3, label=name, color=color)
ax.axhline(0, color="black", lw=1)
ax.set_xscale("log")
ax.set_xlabel("Number of time steps")
ax.set_ylabel("Monte Carlo price minus exact price ($)")
ax.set_title("ATM call, calibrated Heston parameters (Feller violated)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/euler_vs_qe.png")
print("\nfigure saved: figures/euler_vs_qe.png")
