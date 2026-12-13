"""Experiment 03 - Delta by finite differences, and why 'the' Delta depends on an assumption about volatility.

A. Method check on a plain call whose Delta is known exactly (Black-Scholes N(d1); Heston e^{-qT} P1).
B. Delta of the 90 % down-and-out call (strike and barrier fixed in dollars, common random numbers).
C. Four Deltas for the same plain call, depending on what is assumed to happen to the volatility when the spot moves.
"""
import numpy as np
from common import (FIG_DIR, HESTON, Q, R, SPOT, SVI1, T1, heston_args, setup_matplotlib)
from scipy.stats import norm

from src.black_scholes import bs_call_price, bs_vega, implied_vol
from src.heston import heston_call_delta, heston_call_price
from src.monte_carlo import simulate_GBM, simulate_heston_QE
from src.svi import svi_total_variance

K, T = SPOT, T1
disc = np.exp(-R * T)
ref = heston_call_price(K, SPOT, *heston_args(), R, Q, T)
vol = implied_vol(ref, SPOT, K, T, R, Q)
H_BAR = 0.90 * SPOT
N_STEPS, N_PATHS = 100, 300_000
eps = 0.01 * SPOT


def mc_price(model, S0, barrier=True):
    if model == "heston":
        m, S = simulate_heston_QE(S0, *heston_args(), R, Q, T, N_STEPS, N_PATHS, seed=42)
    else:
        m, S = simulate_GBM(S0, vol, R, Q, T, N_STEPS, N_PATHS, seed=42)
    pay = disc * np.maximum(S - K, 0)
    return (pay * (m > H_BAR)).mean() if barrier else pay.mean()


d1 = (np.log(SPOT / K) + (R - Q + 0.5 * vol**2) * T) / (vol * np.sqrt(T))
delta_bs_exact = np.exp(-Q * T) * norm.cdf(d1)
delta_h_exact = heston_call_delta(K, SPOT, *heston_args(), R, Q, T)

print("A. Method check on a PLAIN call (central difference, +/-1 % of spot, same random numbers)")
for model, exact in [("bs", delta_bs_exact), ("heston", delta_h_exact)]:
    fd = (mc_price(model, SPOT + eps, False) - mc_price(model, SPOT - eps, False)) / (2 * eps)
    print(f"   {model:<7}: finite-difference Monte Carlo = {fd:.4f} | exact = {exact:.4f}")

print(f"\nB. 90 % down-and-out call: strike {K:.2f}, barrier {H_BAR:.2f} (fixed), matched BS vol {vol:.2%}")
shifts = [-0.02, -0.01, 0.0, 0.01, 0.02]
prices = {s: (mc_price("heston", SPOT * (1 + s)), mc_price("bs", SPOT * (1 + s))) for s in shifts}
for s in shifts:
    print(f"   spot {s:+.0%} ({SPOT * (1 + s):8.2f}): Heston {prices[s][0]:8.4f} | BS {prices[s][1]:8.4f}")
for h in (0.01, 0.02):
    dH = (prices[h][0] - prices[-h][0]) / (2 * h * SPOT)
    dB = (prices[h][1] - prices[-h][1]) / (2 * h * SPOT)
    print(f"   Delta with a +/-{h:.0%} bump: Heston {dH:.4f} | BS {dB:.4f}   [(P+ - P-) / (2 x {h * SPOT:.3f})]")

print("\nC. One plain call (strike = spot), four Deltas")
vega = bs_vega(SPOT, K, T, R, vol, Q)
print(f"   (1) Black-Scholes, volatility frozen at {vol:.2%}: {delta_bs_exact:.4f}")
# (2) market smile (fitted SVI, maturity 1) assumed to move with the spot (same vol for the same K/F)
def vol_smile(S):
    k = np.log(K / (S * np.exp((R - Q) * T)))
    return np.sqrt(svi_total_variance(k, SVI1["a"], SVI1["b"], SVI1["rho"], SVI1["m"], SVI1["sigma"]) / T)
c_up = bs_call_price(SPOT + eps, K, T, R, vol_smile(SPOT + eps), Q)
c_dn = bs_call_price(SPOT - eps, K, T, R, vol_smile(SPOT - eps), Q)
print(f"   (2) market smile (SVI) moving with the spot: {(c_up - c_dn) / (2 * eps):.4f}"
      f"   [vol of this strike: {vol_smile(SPOT - eps):.3%} at spot -1 %, {vol_smile(SPOT + eps):.3%} at +1 %]")
# (3) Heston, variance held fixed when the spot is bumped, with the decomposition delta_BS + vega * dsigma/dS
iv_up = implied_vol(heston_call_price(K, SPOT + eps, *heston_args(), R, Q, T), SPOT + eps, K, T, R, Q)
iv_dn = implied_vol(heston_call_price(K, SPOT - eps, *heston_args(), R, Q, T), SPOT - eps, K, T, R, Q)
print(f"   (3) Heston, initial variance held fixed: {delta_h_exact:.4f}"
      f"   [vol of this strike: {iv_dn:.3%} at spot -1 %, {iv_up:.3%} at +1 %]")
print(f"       decomposition: delta_BS {delta_bs_exact:.4f} + Vega x dsigma/dS {vega * (iv_up - iv_dn) / (2 * eps):+.4f}"
      f" = {delta_bs_exact + vega * (iv_up - iv_dn) / (2 * eps):.4f}")
# (4) Heston minimum-variance delta: dC/dS + (rho sigma_v / S) dC/dv0
dv = 1e-4
p = dict(HESTON)
c_hi = heston_call_price(K, SPOT, p["v0"] + dv, p["kappa"], p["theta"], p["sigma_v"], p["rho"], R, Q, T)
c_lo = heston_call_price(K, SPOT, p["v0"] - dv, p["kappa"], p["theta"], p["sigma_v"], p["rho"], R, Q, T)
dC_dv = (c_hi - c_lo) / (2 * dv)
corr = p["rho"] * p["sigma_v"] / SPOT * dC_dv
print(f"   (4) Heston minimum-variance delta (variance falls on average when the spot rises, rho < 0): "
      f"{delta_h_exact + corr:.4f}   [dC/dv0 = {dC_dv:.1f}, correction {corr:+.4f}]")

plt = setup_matplotlib()
fig, ax = plt.subplots(figsize=(7, 4.2))
xs = [SPOT * (1 + s) for s in shifts]
ax.plot(xs, [prices[s][0] for s in shifts], "o-", label="Heston", color="tab:green")
ax.plot(xs, [prices[s][1] for s in shifts], "s-", label="Black-Scholes (matched vol)", color="tab:blue")
ax.set_xlabel("Starting spot of the SPY ($)")
ax.set_ylabel("Barrier option price ($)")
ax.set_title("Price of the 90 % down-and-out call versus spot (strike and barrier fixed)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/delta_price_vs_spot.png")
print("\nfigure saved: figures/delta_price_vs_spot.png")
