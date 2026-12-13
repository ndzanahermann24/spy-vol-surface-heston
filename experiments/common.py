"""Shared helpers for the experiments: reference parameters, smoothed smile, plotting style."""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.black_scholes import bs_call_price, bs_vega, implied_vol          # noqa: E402
from src.svi import svi_total_variance                                       # noqa: E402

with open(os.path.join(ROOT, "config", "reference_params.json")) as f:
    CFG = json.load(f)

SPOT = CFG["market"]["spot"]
R = CFG["market"]["r"]
Q = CFG["market"]["q"]
T1 = CFG["snapshot"]["days_1"] / 365
T2 = CFG["snapshot"]["days_2"] / 365
HESTON = CFG["heston_single_maturity"]          # calibrated on maturity 1 only (notebook cell 17)
HESTON_JOINT = CFG["heston_joint"]              # calibrated jointly on maturities 1 and 2 (notebook cell 24)
SVI1 = CFG["svi_maturity_1"]
SVI2 = CFG["svi_maturity_2"]
FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")


def heston_args(p=None):
    """Heston parameters as the positional tuple (v0, kappa, theta, sigma_v, rho)."""
    p = HESTON if p is None else p
    return p["v0"], p["kappa"], p["theta"], p["sigma_v"], p["rho"]


def smoothed_smile(T=T1, svi=SVI1):
    """Smoothed market smile rebuilt from the fitted SVI: strikes 690..835 (step 1) and 840.

    Returns strikes, implied vols, call prices and Black-Scholes vegas. This is a PROXY of the real smile
    (no jumps, no noise), used where the raw option chain is not needed.
    """
    strikes = np.append(np.arange(CFG["proxy_smile"]["strike_min"], CFG["proxy_smile"]["strike_max_dense"] + 1.0, 1.0),
                        CFG["proxy_smile"]["strike_extra"])
    F = SPOT * np.exp((R - Q) * T)
    k = np.log(strikes / F)
    ivs = np.sqrt(svi_total_variance(k, svi["a"], svi["b"], svi["rho"], svi["m"], svi["sigma"]) / T)
    prices = bs_call_price(SPOT, strikes, T, R, ivs, Q)
    vegas = bs_vega(SPOT, strikes, T, R, ivs, Q)
    return strikes, ivs, prices, vegas


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    return plt
