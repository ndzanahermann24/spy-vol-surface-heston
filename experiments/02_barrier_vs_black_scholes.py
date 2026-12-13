"""Experiment 02 - Down-and-out call: Heston versus Black-Scholes for several barrier levels.

Design
  * Strike K = spot (at the money), 32 days, barrier H = x % of spot (always below the strike).
  * Black-Scholes uses the volatility that reproduces EXACTLY the Heston price of the plain call with the
    same strike, so that both models agree on the vanilla and any difference is due to their dynamics.
  * Barrier price = vanilla price - discount, where discount = E[ e^{-rT} (S_T - K)^+ 1{barrier touched} ]
    (what the barrier removes from the vanilla). Both models are monitored on the SAME number of dates.
  * Reference for Black-Scholes: closed form for continuous monitoring (src.black_scholes) and the
    Broadie-Glasserman-Kou continuity correction (a discretely monitored barrier behaves like a continuous
    barrier shifted away by exp(-0.5826 sigma sqrt(dt))).
"""
import time

import numpy as np
from common import (FIG_DIR, Q, R, SPOT, T1, heston_args, setup_matplotlib)

from src.black_scholes import bs_call_price, bs_down_and_out_call, implied_vol
from src.heston import heston_call_price
from src.monte_carlo import simulate_GBM, simulate_heston_QE

K, T = SPOT, T1
disc = np.exp(-R * T)
ref = heston_call_price(K, SPOT, *heston_args(), R, Q, T)
vol = implied_vol(ref, SPOT, K, T, R, Q)
sd = vol * np.sqrt(T)
VOL_MARKET_ATM = 0.1387   # approximate market ATM vol used by the notebook's single-barrier cell (recovered, see config)

print(f"Plain call price (Heston, semi-closed form) = {ref:.4f}")
print(f"Matched Black-Scholes volatility            = {vol:.4%}")
print(f"BS price with the notebook's market ATM vol ({VOL_MARKET_ATM:.2%}) = {bs_call_price(SPOT, K, T, R, VOL_MARKET_ATM, Q):.4f}"
      f"  (+{bs_call_price(SPOT, K, T, R, VOL_MARKET_ATM, Q) - ref:.3f} versus Heston: an unmatched volatility inflates the BS side)")
print(f"One standard deviation of the move over the option life: sigma*sqrt(T) = {sd:.2%}\n")


def discount(min_S, S_T, level):
    """Discounted vanilla payoff on the paths that touch the barrier, and its 95 % half-width."""
    loss = disc * np.maximum(S_T - K, 0) * (min_S <= level)
    return loss.mean(), 1.96 * loss.std() / np.sqrt(len(loss))


# ---------------------------------------------------------------- A. several barrier levels, 800 monitoring dates
N_STEPS, N_PATHS = 800, 400_000
t0 = time.time()
mB, SB = simulate_GBM(SPOT, vol, R, Q, T, N_STEPS, N_PATHS, seed=5)
mH, SH = simulate_heston_QE(SPOT, *heston_args(), R, Q, T, N_STEPS, N_PATHS, seed=5)
print(f"A. {N_PATHS:,} paths, {N_STEPS} monitoring dates (simulated in {time.time() - t0:.0f}s)")
print(f"{'barrier':>8} {'dist (sd)':>9} | {'disc. BS (MC)':>14} {'disc. Heston':>16} | {'BS exact (cont.)':>16} | "
      f"{'price BS':>9} {'price Heston':>12} {'gap %':>7} {'touch Heston':>12}")
levels = [0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99]
gap_pct = []
for p in levels:
    H = SPOT * p
    dB, eB = discount(mB, SB, H)
    dH, eH = discount(mH, SH, H)
    exact = ref - bs_down_and_out_call(SPOT, K, H, T, R, vol, Q)
    pB, pH = ref - dB, ref - dH
    gap_pct.append((pB - pH) / pB * 100)
    print(f"{p:>8.0%} {-np.log(p) / sd:>9.2f} | {dB:>8.4f}+/-{eB:.4f} {dH:>9.4f}+/-{eH:.4f} | {exact:>16.4f} | "
          f"{pB:>9.3f} {pH:>12.3f} {gap_pct[-1]:>6.2f}% {(mH <= H).mean():>11.2%}", flush=True)

# ---------------------------------------------------------------- B. convergence with the number of monitoring dates
print("\nB. Convergence with the number of monitoring dates (300,000 paths). 'gap' = price gap (Heston cheaper), % of BS price")
conv_levels = [0.99, 0.97, 0.95]
conv = {p: [] for p in conv_levels}
print(f"{'dates':>6} | " + " | ".join(f"{p:.0%}: disc.BS  BGK-pred  disc.H   gap%".rjust(40) for p in conv_levels))
for n in [100, 400, 800, 1600]:
    mB2, SB2 = simulate_GBM(SPOT, vol, R, Q, T, n, 300_000, seed=5)
    mH2, SH2 = simulate_heston_QE(SPOT, *heston_args(), R, Q, T, n, 300_000, seed=5)
    cells = []
    for p in conv_levels:
        H = SPOT * p
        dB, _ = discount(mB2, SB2, H)
        dH, _ = discount(mH2, SH2, H)
        H_eff = H * np.exp(-0.5826 * vol * np.sqrt(T / n))
        bgk = ref - bs_down_and_out_call(SPOT, K, H_eff, T, R, vol, Q)
        gap = (dH - dB) / (ref - dB) * 100
        conv[p].append((n, dB, bgk, dH, gap))
        cells.append(f"{dB:>8.4f} {bgk:>9.4f} {dH:>8.4f} {gap:>6.2f}%")
    print(f"{n:>6} | " + " | ".join(c.rjust(40) for c in cells), flush=True)
print("exact continuous BS discount: " + ", ".join(
    f"{p:.0%}: {ref - bs_down_and_out_call(SPOT, K, SPOT * p, T, R, vol, Q):.4f}" for p in conv_levels))

# ---------------------------------------------------------------- figures
plt = setup_matplotlib()
fig, ax = plt.subplots(figsize=(7, 4.2))
bars = ax.bar([f"{p:.0%}" for p in levels], gap_pct, color="tab:blue")
ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
ax.set_xlabel("Barrier level (% of spot, strike = spot)")
ax.set_ylabel("Heston cheaper than Black-Scholes (% of BS price)")
ax.set_title(f"Down-and-out call: price gap between models ({N_STEPS} monitoring dates)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/barrier_price_gap.png")

fig, ax = plt.subplots(figsize=(7, 4.2))
n_axis = [c[0] for c in conv[0.97]]
ax.plot(n_axis, [c[1] for c in conv[0.97]], "o-", label="Black-Scholes, Monte Carlo (discrete monitoring)", color="tab:blue")
ax.plot(n_axis, [c[2] for c in conv[0.97]], "s--", label="Black-Scholes, closed form + Broadie-Glasserman-Kou shift", color="tab:cyan")
ax.axhline(ref - bs_down_and_out_call(SPOT, K, SPOT * 0.97, T, R, vol, Q), color="tab:blue", ls=":", label="Black-Scholes, closed form (continuous monitoring)")
ax.plot(n_axis, [c[3] for c in conv[0.97]], "o-", label="Heston, Monte Carlo QE (discrete monitoring)", color="tab:green")
ax.set_xscale("log")
ax.set_xlabel("Number of monitoring dates")
ax.set_ylabel("Discount removed by the 97 % barrier ($)")
ax.set_title("Discrete monitoring bias (barrier at 97 % of spot)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/barrier_monitoring_convergence.png")
print("\nfigures saved: figures/barrier_price_gap.png, figures/barrier_monitoring_convergence.png")
