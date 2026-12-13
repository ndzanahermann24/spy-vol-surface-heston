"""Black-Scholes-Merton tools: pricing, Vega, implied volatility and a closed-form barrier benchmark.

Conventions used throughout the project
---------------------------------------
S      spot price of the underlying
K      strike
T      time to maturity in years (calendar days / 365)
r      continuously compounded risk-free rate (decimal, e.g. 0.04 for 4 %)
q      continuous dividend yield (decimal)
sigma  volatility (decimal, e.g. 0.20 for 20 %)
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_call_price(S, K, T, r, sigma, q=0.0):
    """Price of a European call under Black-Scholes-Merton.

    C = S e^{-qT} N(d1) - K e^{-rT} N(d2),
    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)),  d2 = d1 - sigma sqrt(T).
    """
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_vega(S, K, T, r, sigma, q=0.0):
    """Vega = dC/dsigma = S e^{-qT} phi(d1) sqrt(T) (dollars of price per unit of volatility)."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(market_price, S, K, T, r, q=0.0):
    """Black-Scholes implied volatility of a call, found with Brent's method on [1e-6, 5].

    The Black-Scholes price is increasing in sigma (Vega > 0), from the floor
    max(S e^{-qT} - K e^{-rT}, 0) (sigma -> 0) to the cap S e^{-qT} (sigma -> infinity).
    A price outside this interval has no implied volatility and np.nan is returned.
    """
    def objective(sigma):
        return bs_call_price(S, K, T, r, sigma, q) - market_price

    try:
        return brentq(objective, 1e-6, 5.0)
    except ValueError:
        return np.nan


def bs_down_and_out_call(S, K, H, T, r, sigma, q=0.0):
    """Closed-form price of a continuously monitored down-and-out call (barrier H <= K, H < S, no rebate).

    Method of images (reflection principle):
        C_do = C(S, K) - (H/S)^{2 nu} C(H^2 / S, K),   nu = (r - q - sigma^2 / 2) / sigma^2
    which is the Reiner-Rubinstein (1991) / Hull formula written as a vanilla call price evaluated
    at the reflected spot H^2 / S.
    """
    if not (H <= K and H < S):
        raise ValueError("This closed form requires H <= K and H < S.")
    nu = (r - q - 0.5 * sigma**2) / sigma**2
    return bs_call_price(S, K, T, r, sigma, q) - (H / S) ** (2.0 * nu) * bs_call_price(H**2 / S, K, T, r, sigma, q)
