# Patch cells for notebook.ipynb  (percent format: each "# %%" starts a notebook cell)
#
# The notebook of 2026-09-28 reproduces the whole pipeline but predates a few improvements made while the
# project was being written up. Paste these cells where indicated. They need the updated `src/` of this
# repository (new helpers: heston_call_delta, bs_down_and_out_call) and the variables created by the notebook
# up to its Monte Carlo validation cell (spot, r, q, T, params_h, ref, calls, maturity, jours_restants, today).

# %% [markdown]
# ## PATCH 1 - after the cell that fills calls["implied_vol"]: sanity checks of the implied-vol inversion

# %%
# Round trip: price an option with a KNOWN volatility, then recover it
row = calls.iloc[0]
price_test = bs_call_price(spot, row["strike"], T, r, 0.20, q)
print("Recovered volatility:", implied_vol(price_test, spot, row["strike"], T, r, q))        # expected: 0.2

# Floor diagnostic: an option priced below its discounted intrinsic value has no implied volatility
floor = spot * np.exp(-q * T) - calls["strike"] * np.exp(-r * T)
print("Options priced below the no-arbitrage floor:", int((calls["mid_price"] <= floor).sum()))
print("Implied vol min / max:", f"{calls['implied_vol'].min():.2%} / {calls['implied_vol'].max():.2%}")
print(f"r = {r:.4%} | q = {q:.4%}")

# %% [markdown]
# ## PATCH 2 - end of the data part: freeze the snapshot (run once, online)

# %%
import json
import os

os.makedirs("data", exist_ok=True)
calls.to_csv("data/calls_maturite1.csv")                      # keeps the index of the table
with open("data/parametres.json", "w") as f:
    json.dump({"date_snapshot": str(today), "maturity": maturity, "jours_restants": int(jours_restants),
               "spot": float(spot), "r": float(r), "q": float(q)}, f, indent=2)

# %% [markdown]
# ## PATCH 3 - (optional) offline mode: replace the Yahoo cells by the frozen snapshot
# Restart the kernel, run the import cell, then run this cell and continue below the implied-vol cell.

# %%
import json
import pandas as pd

calls = pd.read_csv("data/calls_maturite1.csv", index_col=0, float_precision="round_trip")   # round_trip: exact floats
p = json.load(open("data/parametres.json"))
spot, r, q = p["spot"], p["r"], p["q"]
maturity, jours_restants = p["maturity"], p["jours_restants"]
T = jours_restants / 365
row = calls.iloc[0]
from src.black_scholes import bs_call_price, implied_vol

# %% [markdown]
# ## PATCH 4 - right after the Monte Carlo validation cell: is the notebook state consistent?
# `ref` was computed earlier; if spot, r, q or T were re-run since (live data), `ref_check` will differ.

# %%
from src.heston import heston_call_price

ref_check = heston_call_price(spot, spot, params_h["v0"], params_h["kappa"], params_h["theta"],
                              params_h["sigma_v"], params_h["rho"], r, q, T)
print(f"spot = {spot:.4f} | r = {r:.4%} | q = {q:.4%} | T = {T:.5f} ({jours_restants} days) | maturity {maturity}")
print(f"ref (stored) = {ref:.4f} | ref recomputed now = {ref_check:.4f}")
print(f"implied vol of ref_check: {implied_vol(ref_check, spot, spot, T, r, q):.4%}")

# %% [markdown]
# ## PATCH 5 - replaces the single-barrier cell: matched Black-Scholes volatility and several barrier levels
# Black-Scholes gets the volatility that reproduces the Heston price of the plain call (same strike), so both
# models agree on the vanilla. Barrier price = vanilla price - discount (what the barrier removes).

# %%
import matplotlib.pyplot as plt
from src.monte_carlo import simulate_GBM, simulate_heston_QE

n_steps_b, n_paths_b = 800, 300_000          # a barrier is only detected on the simulated dates: use many
K_barriere = spot                            # at-the-money strike

vol_bs = implied_vol(ref, spot, K_barriere, T, r, q)
print(f"Matched Black-Scholes volatility: {vol_bs:.2%} (common plain-call price: {ref:.4f})")

min_h, ST_h = simulate_heston_QE(spot, params_h["v0"], params_h["kappa"], params_h["theta"],
                                 params_h["sigma_v"], params_h["rho"], r, q, T, n_steps_b, n_paths_b, seed=1)
min_bs, ST_bs = simulate_GBM(spot, vol_bs, r, q, T, n_steps_b, n_paths_b, seed=1)


def discount(min_S, S_T, level):
    loss = np.exp(-r * T) * np.maximum(S_T - K_barriere, 0) * (min_S <= level)
    return loss.mean(), 1.96 * loss.std() / np.sqrt(len(loss))


percents = [0.85, 0.90, 0.92, 0.95, 0.97, 0.99]
gaps = []
print(f"{'Barrier':>8} | {'BS price':>8} | {'Heston price':>12} | {'Gap':>7} | Gap above Monte Carlo noise?")
for pct in percents:
    dh, eh = discount(min_h, ST_h, spot * pct)
    db, eb = discount(min_bs, ST_bs, spot * pct)
    price_h, price_bs = ref - dh, ref - db
    gaps.append((price_bs - price_h) / price_bs * 100)
    print(f"{pct:>8.0%} | {price_bs:8.3f} | {price_h:12.3f} | {gaps[-1]:6.2f}% | {'yes' if abs(dh - db) > np.hypot(eh, eb) else 'no'}")

plt.figure(figsize=(7, 4))
plt.bar([f"{p:.0%}" for p in percents], gaps)
plt.xlabel("Barrier level (% of spot)")
plt.ylabel("Heston cheaper than BS (%)")
plt.title("Barrier price gap between the models")
plt.grid(True, axis="y")
plt.show()

# %% [markdown]
# ## PATCH 6 - replaces the Delta cell: finite differences, with a plain-call check where the exact Delta is known

# %%
from scipy.stats import norm
from src.heston import heston_call_delta

n_steps_d, n_paths_d = 100, 300_000
eps = 0.01 * spot                            # +/- 1 % bump of the spot
barrier_level = 0.90 * spot                  # strike and barrier stay fixed in dollars when the spot is bumped


def mc_price(model, S0, barrier=True, seed=42):
    if model == "heston":
        m, S = simulate_heston_QE(S0, params_h["v0"], params_h["kappa"], params_h["theta"],
                                  params_h["sigma_v"], params_h["rho"], r, q, T, n_steps_d, n_paths_d, seed=seed)
    else:
        m, S = simulate_GBM(S0, vol_bs, r, q, T, n_steps_d, n_paths_d, seed=seed)
    payoff = np.exp(-r * T) * np.maximum(S - K_barriere, 0)
    return (payoff * (m > barrier_level)).mean() if barrier else payoff.mean()


def fd_delta(model, barrier=True):
    # same seed for both prices: the two runs use the same random scenarios, shifted starting point
    return (mc_price(model, spot + eps, barrier) - mc_price(model, spot - eps, barrier)) / (2 * eps)


d1 = (np.log(spot / K_barriere) + (r - q + 0.5 * vol_bs**2) * T) / (vol_bs * np.sqrt(T))
print("Method check on a PLAIN call (exact Delta known):")
print(f"   Black-Scholes: finite difference {fd_delta('bs', False):.4f} | exact {np.exp(-q * T) * norm.cdf(d1):.4f}")
print(f"   Heston       : finite difference {fd_delta('heston', False):.4f} | exact "
      f"{heston_call_delta(K_barriere, spot, params_h['v0'], params_h['kappa'], params_h['theta'], params_h['sigma_v'], params_h['rho'], r, q, T):.4f}")
print("90 % down-and-out call:")
print(f"   Delta Heston = {fd_delta('heston'):.4f} | Delta Black-Scholes = {fd_delta('bs'):.4f}")
