"""Experiment 00 - Is the smile real or a measurement artefact? (bid-ask implied-vol intervals)

Uses the bid/ask quotes printed by the notebook for the first and last strikes of maturity 1 (snapshot
2026-09-28). For each option, the bid and the ask are converted into implied volatilities: every volatility
that reproduces a price inside the quoted spread is compatible with the market. If Black-Scholes were right
with a single volatility, that volatility would have to lie in ALL these intervals at once.
"""
import numpy as np
from common import Q, R, SPOT, T1

from src.black_scholes import bs_vega, implied_vol

# (strike, bid, ask) as printed by the notebook (cell 4)
QUOTES = [(690, 77.76, 80.92), (691, 76.71, 80.28), (692, 75.82, 78.98), (693, 74.85, 78.01), (694, 73.81, 77.38),
          (832, 0.16, 0.17), (833, 0.15, 0.16), (834, 0.14, 0.15), (835, 0.14, 0.15), (840, 0.11, 0.12)]

print("strike |   bid    ask  | IV(bid)  IV(mid)  IV(ask) | width (vol points) | Vega ($ per vol point) | 1 cent = (vol points)")
intervals = {}
for K, bid, ask in QUOTES:
    lo, mid, hi = (implied_vol(p, SPOT, float(K), T1, R, Q) for p in (bid, (bid + ask) / 2, ask))
    intervals[K] = (lo, hi)
    vega_pt = bs_vega(SPOT, float(K), T1, R, mid, Q) / 100
    print(f"{K:>6} | {bid:>6.2f} {ask:>6.2f} | {lo:.4f}  {mid:.4f}  {hi:.4f} | {(hi - lo) * 100:>18.2f} | {vega_pt:>22.4f} | {0.01 / vega_pt:>8.3f}")

lo_left, hi_left = intervals[690]
lo_right, hi_right = intervals[840]
print(f"\nStrike 690: compatible vols in [{lo_left:.2%}, {hi_left:.2%}]   Strike 840: compatible vols in [{lo_right:.2%}, {hi_right:.2%}]")
print(f"Intervals overlap: {max(lo_left, lo_right) <= min(hi_left, hi_right)}  |  gap between them: {(lo_left - hi_right) * 100:.2f} vol points")

floor = SPOT * np.exp(-Q * T1) - 690 * np.exp(-R * T1)
print(f"\nStrike 690: mid price 79.340, discounted intrinsic value (floor) {floor:.3f} -> only {79.34 - floor:.3f} $ "
      f"({(79.34 - floor) / 79.34:.1%} of the price) carries information about volatility")
