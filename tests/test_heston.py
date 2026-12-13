import numpy as np
import pytest

from src.black_scholes import bs_call_price, bs_vega, implied_vol
from src.heston import (calibrate_heston, calibrate_heston_multi, heston_call_delta, heston_call_price,
                        heston_call_prices_fast, heston_char_func, parameters_at_bounds)

S, R, Q, T = 765.61, 0.04057, 0.009905, 32 / 365
P = dict(v0=0.02, kappa=2.0, theta=0.03, sigma_v=0.5, rho=-0.7)


def test_characteristic_function_martingale_property():
    """phi(-i) = E[S_T] = forward, whatever the volatility parameters."""
    phi = heston_char_func(-1j, S, 0.02, 2.0, 0.02, 0.3, -0.7, R, Q, T)
    assert phi.real == pytest.approx(S * np.exp((R - Q) * T), rel=1e-12)
    assert abs(phi.imag) < 1e-9


def test_black_scholes_limit_when_vol_of_vol_vanishes():
    gap = [abs(heston_call_price(690.0, S, 0.04, 2.0, 0.04, sv, -0.5, R, Q, T) - bs_call_price(S, 690.0, T, R, 0.2, Q))
           for sv in (0.1, 0.02, 0.005)]
    assert gap[0] > gap[1] > gap[2] and gap[2] < 6e-3


def test_fast_pricer_matches_adaptive_quadrature():
    strikes = np.linspace(690, 840, 8)
    fast = heston_call_prices_fast(strikes, S, *P.values(), R, Q, T)
    slow = np.array([heston_call_price(K, S, *P.values(), R, Q, T) for K in strikes])
    assert np.max(np.abs(fast - slow)) < 1e-6


def test_prices_respect_no_arbitrage_bounds_including_long_maturity():
    for maturity in (T, 1.0, 5.0):          # long maturities are where the original 1993 formulation breaks
        for K in (600.0, S, 900.0):
            c = heston_call_price(K, S, *P.values(), R, Q, maturity)
            assert max(S * np.exp(-Q * maturity) - K * np.exp(-R * maturity), 0) <= c <= S * np.exp(-Q * maturity)


def test_delta_equals_derivative_of_price():
    h = 1e-3 * S
    fd = (heston_call_price(S, S + h, *P.values(), R, Q, T) - heston_call_price(S, S - h, *P.values(), R, Q, T)) / (2 * h)
    assert heston_call_delta(S, S, *P.values(), R, Q, T) == pytest.approx(fd, abs=1e-4)


def _synthetic_market(strikes, truth, maturity):
    prices = heston_call_prices_fast(strikes, S, *truth.values(), R, Q, maturity, n_nodes=400, u_max=500)
    ivs = np.array([implied_vol(p, S, K, maturity, R, Q) for p, K in zip(prices, strikes)])
    return prices, bs_vega(S, strikes, maturity, R, ivs, Q), ivs


def test_calibration_recovers_known_parameters():
    truth = dict(v0=0.015, kappa=3.0, theta=0.03, sigma_v=0.6, rho=-0.75)
    strikes = S * np.linspace(0.9, 1.1, 30)
    prices, vegas, ivs = _synthetic_market(strikes, truth, T)
    v_atm = ivs[np.argmin(np.abs(strikes / S - 1))] ** 2
    starts = [dict(v0=v_atm, kappa=2.0, theta=v_atm, sigma_v=0.5, rho=-0.7)]
    found, rmse, _ = calibrate_heston(strikes, prices, vegas, S, R, Q, T, starts)
    assert rmse < 1e-3
    for name, value in truth.items():
        assert found[name] == pytest.approx(value, rel=2e-2)


def test_joint_calibration_recovers_known_parameters_on_two_maturities():
    truth = dict(v0=0.015, kappa=3.0, theta=0.03, sigma_v=0.4, rho=-0.75)
    strikes = S * np.linspace(0.9, 1.1, 20)
    blocks = []
    for days in (32, 63):
        prices, vegas, _ = _synthetic_market(strikes, truth, days / 365)
        blocks.append({"T": days / 365, "strikes": strikes, "prices": prices, "vegas": vegas})
    starts = [dict(v0=0.0225, kappa=8.0, theta=0.0225, sigma_v=0.5, rho=-0.6)]
    found, rmse_global, rmse_per, _ = calibrate_heston_multi(blocks, S, R, Q, starts, n_nodes=400, u_max=500)
    assert rmse_global < 1e-2 and len(rmse_per) == 2
    for name, value in truth.items():
        assert found[name] == pytest.approx(value, rel=5e-2)


def test_parameters_at_bounds_flags_pinned_parameters():
    assert parameters_at_bounds(dict(v0=0.02, kappa=20.0, theta=0.03, sigma_v=1.0, rho=-0.5)) == ["kappa"]
    assert parameters_at_bounds(dict(v0=0.02, kappa=2.0, theta=0.03, sigma_v=1.0, rho=-0.5)) == []
