"""Experiment 09 - Heston contains Black-Scholes as the vol-of-vol -> 0 limit (price of a plain call).

With v0 = theta = sigma^2 the variance is constant when sigma_v = 0 and Heston reduces to Black-Scholes with
volatility sigma. The price gap should therefore shrink as sigma_v -> 0 (here: proportionally to sigma_v).
The strike (690), the parameters (v0 = theta = 0.04, kappa = 2, rho = -0.5) and sigma_v = 0.02 are those of the
sanity check of the notebook (which printed Heston 78.0274 vs Black-Scholes 78.0062).
"""
from common import Q, R, SPOT, T1

from src.black_scholes import bs_call_price
from src.heston import heston_call_price

K = 690.0
bs = bs_call_price(SPOT, K, T1, R, 0.20, Q)
print(f"Black-Scholes call (K = {K:.0f}, vol 20 %) = {bs:.6f}\n")
print(f"{'sigma_v':>8} | {'Heston':>10} | {'gap':>9} | gap / sigma_v")
for sv in [0.5, 0.1, 0.02, 0.005, 0.001]:
    h = heston_call_price(K, SPOT, 0.04, 2.0, 0.04, sv, -0.5, R, Q, T1)
    print(f"{sv:>8} | {h:10.6f} | {h - bs:+9.6f} | {(h - bs) / sv:10.3f}")
