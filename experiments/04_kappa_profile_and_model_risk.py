"""Experiment 04 - Is kappa identified by one maturity, and does it matter for a barrier price?

Market used: the SMOOTHED smile rebuilt from the fitted SVI of maturity 1 (see config/reference_params.json),
a proxy of the real smile (the raw option chain is not stored in the repository).

A. Free calibration with the bounds of src/heston.py (compare with the notebook: kappa on its bound, sigma_v ~ 2.4).
B. Profile: kappa is imposed, the 4 other parameters are re-calibrated.
C. Model risk: for several kappa values that fit the smile almost equally well, the discount removed by a
   down-and-out barrier (what the barrier costs) and the Delta of a plain call.
"""
import argparse
import json
import os
import time

import numpy as np
from common import (FIG_DIR, Q, R, SPOT, T1, setup_matplotlib, smoothed_smile)
from scipy.optimize import least_squares

from src.black_scholes import implied_vol
from src.heston import (calibrate_heston, heston_call_delta, heston_call_price, heston_call_prices_fast,
                        parameters_at_bounds)
from src.monte_carlo import simulate_heston_QE

parser = argparse.ArgumentParser()
parser.add_argument("--stage", choices=["all", "profile", "barrier"], default="all",
                    help="profile = parts A and B (saved to results/kappa_profile.json); barrier = part C (reads that file)")
STAGE = parser.parse_args().stage
QUICK = bool(os.environ.get("QUICK"))
PROFILE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "kappa_profile.json")
strikes, ivs, prices, vegas = smoothed_smile()
v_atm = ivs[np.argmin(np.abs(strikes / SPOT - 1))] ** 2
K, T = SPOT, T1
disc = np.exp(-R * T)

# ------------------------------------------------------------------ A. free calibration
if STAGE in ("all", "profile"):

    starts = [dict(v0=v_atm, kappa=2.0, theta=v_atm, sigma_v=0.5, rho=-0.7),
              dict(v0=v_atm, kappa=5.0, theta=1.5 * v_atm, sigma_v=1.0, rho=-0.9),
              dict(v0=v_atm, kappa=1.0, theta=v_atm, sigma_v=0.3, rho=-0.5)]
    t0 = time.time()
    params, rmse, res = calibrate_heston(strikes, prices, vegas, SPOT, R, Q, T, starts)
    print(f"A. Free calibration on the smoothed smile ({len(strikes)} strikes, {time.time() - t0:.0f}s)")
    print("   ", {k: round(float(v), 5) for k, v in params.items()}, f"| vega-weighted RMSE = {rmse:.3f} vol points")
    print("    on a bound:", parameters_at_bounds(params), "| Feller quantity:",
          round(2 * params["kappa"] * params["theta"] - params["sigma_v"] ** 2, 3))
    print("    notebook (real smile): v0=0.01836 kappa=20 theta=0.03459 sigma_v=2.43921 rho=-0.6394, RMSE 0.666\n")



# ------------------------------------------------------------------ B. profile in kappa

def calibrate_fixed_kappa(kappa):
    lower, upper = [1e-4, 1e-4, 0.05, -0.999], [1.0, 1.0, 12.0, 0.999]      # v0, theta, sigma_v, rho
    def resid(x):
        v0, th, sv, rh = x
        return (heston_call_prices_fast(strikes, SPOT, v0, kappa, th, sv, rh, R, Q, T) - prices) / vegas
    best = None
    for s in ([v_atm, v_atm, 0.5, -0.7], [v_atm, 1.5 * v_atm, 1.5, -0.9], [v_atm, v_atm, 3.0, -0.6]):
        sol = least_squares(resid, s, bounds=(lower, upper), x_scale="jac", max_nfev=100)
        if best is None or sol.cost < best.cost:
            best = sol
    return best


def avg_vol(v0, kappa, th):
    """Square root of the expected average variance over [0, T]: theta + (v0 - theta)(1 - e^{-kappa T})/(kappa T)."""
    return np.sqrt(th + (v0 - th) * (1 - np.exp(-kappa * T)) / (kappa * T))


kappas = [0.5, 1, 2, 5, 10, 20, 40, 80]
profile = {}
if STAGE in ("all", "profile"):

    print("B. Profile in kappa (kappa imposed, 4 other parameters re-calibrated)")
    print(f"{'kappa':>6} {'RMSE':>7} {'v0':>8} {'theta':>8} {'sigma_v':>8} {'rho':>7} {'avg vol':>8} {'ATM IV':>8} {'half-life (d)':>13}")
    for kap in kappas:
        sol = calibrate_fixed_kappa(kap)
        v0, th, sv, rh = sol.x
        c = heston_call_price(K, SPOT, v0, kap, th, sv, rh, R, Q, T)
        iv_atm = implied_vol(c, SPOT, K, T, R, Q)
        profile[kap] = dict(v0=v0, kappa=float(kap), theta=th, sigma_v=sv, rho=rh, rmse=float(np.sqrt(np.mean(sol.fun ** 2)) * 100))
        print(f"{kap:>6} {profile[kap]['rmse']:>7.3f} {v0:>8.5f} {th:>8.5f} {sv:>8.3f} {rh:>7.3f} {avg_vol(v0, kap, th):>8.2%} "
              f"{iv_atm:>8.2%} {np.log(2) / kap * 365:>13.1f}", flush=True)

    with open(PROFILE_FILE, "w") as f:
        json.dump({str(k_): v for k_, v in profile.items()}, f, indent=2)
if STAGE == "barrier":
    with open(PROFILE_FILE) as f:
        profile = {float(k_): v for k_, v in json.load(f).items()}
        profile = {int(k_) if float(k_).is_integer() else k_: v for k_, v in profile.items()}

# ------------------------------------------------------------------ C. model risk on the barrier
if STAGE in ("all", "barrier"):

    n_steps, n_paths = (200, 100_000) if QUICK else (400, 300_000)
    levels = [0.97, 0.95, 0.92, 0.90]
    sets = [2, 5, 10, 20, 40]
    print(f"\nC. Barrier discount and plain-call Delta for several kappa ({n_paths:,} paths, {n_steps} monitoring dates)")
    print(f"{'kappa':>6} {'RMSE':>6} {'ATM IV':>7} {'vanilla':>8} {'Delta':>6} | " + " ".join(f"disc {p:.0%}".rjust(15) for p in levels))
    model_risk = {}
    for kap in sets:
        p = profile[kap]
        args = (p["v0"], p["kappa"], p["theta"], p["sigma_v"], p["rho"])
        c = heston_call_price(K, SPOT, *args, R, Q, T)
        delta = heston_call_delta(K, SPOT, *args, R, Q, T)
        m, S = simulate_heston_QE(SPOT, *args, R, Q, T, n_steps, n_paths, seed=7)
        row = []
        for lv in levels:
            loss = disc * np.maximum(S - K, 0) * (m <= SPOT * lv)
            row.append((loss.mean(), 1.96 * loss.std() / np.sqrt(n_paths)))
        model_risk[kap] = [r_[0] for r_ in row]
        print(f"{kap:>6} {p['rmse']:>6.3f} {implied_vol(c, SPOT, K, T, R, Q):>7.2%} {c:>8.3f} {delta:>6.3f} | "
              + " ".join(f"{m_:>8.3f}+/-{e_:.3f}" for m_, e_ in row), flush=True)
    print("\nVariation of the discount between kappa=40 and kappa=2 (relative to kappa=2):")
    for i, lv in enumerate(levels):
        print(f"   barrier {lv:.0%}: {model_risk[40][i] / model_risk[2][i] - 1:+.0%}")

if STAGE in ("all", "barrier"):
    plt = setup_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(kappas, [profile[k_]["rmse"] for k_ in kappas], "o-")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Imposed kappa")
    axes[0].set_ylabel("Vega-weighted RMSE (vol points)")
    axes[0].set_title("RMSE moves by only 0.14 vol point while kappa varies by a factor 160")
    for lv_i, lv in enumerate(levels):
        axes[1].plot(sets, [model_risk[k_][lv_i] / model_risk[20][lv_i] for k_ in sets], "o-", label=f"barrier {lv:.0%}")
    axes[1].axhline(1, color="black", lw=1)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("kappa (all sets fit the smile within 0.62-0.73 vol points)")
    axes[1].set_ylabel("Barrier discount / discount at kappa = 20")
    axes[1].set_title("Barrier value depends on the weakly identified kappa")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/kappa_profile_model_risk.png")
    print("figure saved: figures/kappa_profile_model_risk.png")
