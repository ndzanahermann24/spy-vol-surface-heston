import numpy as np
import pytest

from src.black_scholes import bs_call_price, bs_down_and_out_call, bs_vega, implied_vol

S, K, T, R, Q = 765.61, 740.0, 32 / 365, 0.04057, 0.009905


@pytest.mark.parametrize("sigma", [0.05, 0.1376, 0.25, 0.8])
def test_implied_vol_round_trip(sigma):
    price = bs_call_price(S, K, T, R, sigma, Q)
    assert implied_vol(price, S, K, T, R, Q) == pytest.approx(sigma, abs=1e-9)


def test_price_is_increasing_in_sigma_above_floor():
    prices = [bs_call_price(S, K, T, R, s, Q) for s in np.linspace(0.05, 1.0, 40)]
    assert np.all(np.diff(prices) > 0)


def test_implied_vol_is_nan_outside_no_arbitrage_bounds():
    floor = S * np.exp(-Q * T) - K * np.exp(-R * T)
    assert np.isnan(implied_vol(floor - 1.0, S, K, T, R, Q))   # below the discounted intrinsic value
    assert np.isnan(implied_vol(0.0, S, K, T, R, Q))           # zero price
    assert np.isnan(implied_vol(S + 5.0, S, K, T, R, Q))       # above the spot


def test_vega_matches_finite_difference():
    h = 1e-5
    fd = (bs_call_price(S, K, T, R, 0.2 + h, Q) - bs_call_price(S, K, T, R, 0.2 - h, Q)) / (2 * h)
    assert bs_vega(S, K, T, R, 0.2, Q) == pytest.approx(fd, rel=1e-6)


def test_down_and_out_limits():
    vanilla = bs_call_price(S, S, T, R, 0.1376, Q)
    assert bs_down_and_out_call(S, S, 1.0, T, R, 0.1376, Q) == pytest.approx(vanilla, abs=1e-9)   # barrier never hit
    assert bs_down_and_out_call(S, S, S * (1 - 1e-9), T, R, 0.1376, Q) == pytest.approx(0.0, abs=1e-3)  # hit at once
    prices = [bs_down_and_out_call(S, S, S * p, T, R, 0.1376, Q) for p in (0.80, 0.90, 0.95, 0.98)]
    assert np.all(np.diff(prices) < 0) and prices[0] <= vanilla       # closer barrier => cheaper


def test_down_and_out_requires_barrier_below_strike_and_spot():
    with pytest.raises(ValueError):
        bs_down_and_out_call(S, S, S * 1.01, T, R, 0.14, Q)


def test_down_and_out_regression_value():
    """Regression value of the closed form at 99 % of spot (the exponent of the image term matters here:
    with the wrong exponent 2*nu + 2 the price would be 6.941)."""
    price = bs_down_and_out_call(S, S, 0.99 * S, T, R, 0.137642, Q)
    assert price == pytest.approx(6.8083, abs=2e-3)


def test_down_and_out_matches_brownian_bridge_monte_carlo():
    """Independent check: Monte Carlo with the exact Brownian-bridge crossing probability between dates
    (unbiased for CONTINUOUS monitoring) must agree with the closed form within statistical error."""
    sig, H = 0.137642, 0.99 * S
    rng = np.random.default_rng(1)
    n_steps, n_paths = 50, 600_000
    dt = T / n_steps
    lnS = np.full(n_paths, np.log(S))
    lnH = np.log(H)
    survive = np.ones(n_paths)
    for _ in range(n_steps):
        nxt = lnS + (R - Q - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * rng.standard_normal(n_paths)
        a, b = np.maximum(lnS - lnH, 0), np.maximum(nxt - lnH, 0)
        p_cross = np.where((lnS > lnH) & (nxt > lnH), np.exp(-2 * a * b / (sig**2 * dt)), 1.0)
        survive *= 1 - p_cross
        survive[nxt <= lnH] = 0.0
        lnS = nxt
    payoff = np.exp(-R * T) * np.maximum(np.exp(lnS) - S, 0) * survive
    se = payoff.std() / np.sqrt(n_paths)
    assert abs(payoff.mean() - bs_down_and_out_call(S, S, H, T, R, sig, Q)) < 4 * se


def test_closed_form_matches_direct_integration_of_the_discounted_payoff():
    """C = e^{-rT} E[(S_T - K)^+] with S_T = F exp(-sigma^2 T / 2 + sigma sqrt(T) Z), integrated numerically."""
    from scipy.integrate import quad
    from scipy.stats import norm

    sig = 0.17
    F = S * np.exp((R - Q) * T)
    d2 = (np.log(F / K) - 0.5 * sig**2 * T) / (sig * np.sqrt(T))          # payoff kink at z = -d2

    def integrand(z):
        return max(F * np.exp(-0.5 * sig**2 * T + sig * np.sqrt(T) * z) - K, 0.0) * norm.pdf(z)

    integral, _ = quad(integrand, -12, 12, points=[-d2], limit=400)
    assert np.exp(-R * T) * integral == pytest.approx(bs_call_price(S, K, T, R, sig, Q), abs=1e-6)
