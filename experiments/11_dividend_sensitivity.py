"""Experiment 11 - How much does the dividend-yield convention move the implied vols?

SPY pays quarterly dividends, but no ex-dividend date falls before the maturities used in the project
(the next one is around the third Friday of December), so the dividend actually paid during the life of these
options is zero. The project nevertheless uses the trailing-12-month yield q as a continuous yield.
Here: prices are generated WITHOUT dividend on the smoothed smile, then inverted with q = 0.99 % to measure the
upward shift that the convention induces on the implied vols (the level of the whole smile moves; no NaN appears).
"""
import numpy as np
from common import Q, R, SPOT, T1, smoothed_smile

from src.black_scholes import bs_call_price, implied_vol

strikes, ivs, _, _ = smoothed_smile()
prices_no_div = bs_call_price(SPOT, strikes, T1, R, ivs, 0.0)
iv_with_q = np.array([implied_vol(p, SPOT, K, T1, R, Q) for p, K in zip(prices_no_div, strikes)])
shift = (iv_with_q - ivs) * 100
atm = int(np.argmin(np.abs(strikes / SPOT - 1)))
floor_gap = SPOT * (1 - np.exp(-Q * T1))
print(f"Prices generated with q = 0, implied vols recovered with q = {Q:.4%}")
print(f"   NaN produced                     : {int(np.isnan(iv_with_q).sum())}")
print(f"   mean shift of the implied vols   : {np.nanmean(shift):+.2f} vol points")
print(f"   shift at the money               : {shift[atm]:+.2f} vol points")
print(f"   largest shift (strike {strikes[int(np.nanargmax(shift))]:.0f})      : {np.nanmax(shift):+.2f} vol points")
print(f"   shift of the no-arbitrage floor  : {floor_gap:.3f} $ (S (1 - e^(-qT)))")
