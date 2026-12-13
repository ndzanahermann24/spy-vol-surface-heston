import numpy as np
import pytest

from src.black_scholes import bs_call_price, bs_down_and_out_call
from src.heston import heston_call_price
from src.monte_carlo import simulate_GBM, simulate_heston_euler, simulate_heston_QE

S, R, Q, T = 765.61, 0.04057, 0.009905, 32 / 365
CALIBRATED = dict(v0=0.01836, kappa=20.0, theta=0.03459, sigma_v=2.43921, rho=-0.6394)   # Feller violated
DISC = np.exp(-R * T)


def _mc(payoff):
    return payoff.mean(), payoff.std() / np.sqrt(len(payoff))


def test_gbm_reproduces_black_scholes_call():
    _, ST = simulate_GBM(S, 0.14, R, Q, T, 20, 200_000, seed=1)
    mean, se = _mc(DISC * np.maximum(ST - S, 0))
    assert abs(mean - bs_call_price(S, S, T, R, 0.14, Q)) < 4 * se


def test_qe_is_a_martingale_under_calibrated_parameters():
    _, ST = simulate_heston_QE(S, *CALIBRATED.values(), R, Q, T, 100, 200_000, seed=2)
    mean, se = _mc(ST)
    assert abs(mean - S * np.exp((R - Q) * T)) < 4 * se


def test_qe_matches_semi_closed_form_even_with_feller_violated():
    assert 2 * CALIBRATED["kappa"] * CALIBRATED["theta"] - CALIBRATED["sigma_v"] ** 2 < 0
    exact = heston_call_price(S, S, *CALIBRATED.values(), R, Q, T)
    _, ST = simulate_heston_QE(S, *CALIBRATED.values(), R, Q, T, 100, 200_000, seed=3)
    mean, se = _mc(DISC * np.maximum(ST - S, 0))
    assert abs(mean - exact) < 4 * se


def test_naive_euler_is_biased_when_feller_is_violated():
    """Documents WHY the QE scheme is used: with 800 steps the full-truncation Euler price stays far from the exact one."""
    exact = heston_call_price(S, S, *CALIBRATED.values(), R, Q, T)
    _, ST = simulate_heston_euler(S, *CALIBRATED.values(), R, Q, T, 800, 100_000, seed=4)
    mean, se = _mc(DISC * np.maximum(ST - S, 0))
    assert mean - exact > 0.3 and mean - exact > 6 * se


def test_qe_barrier_machinery_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    sig = 0.137642
    mH, SH = simulate_heston_QE(S, sig**2, 2.0, sig**2, 0.02, -0.5, R, Q, T, 400, 200_000, seed=5)
    mB, SB = simulate_GBM(S, sig, R, Q, T, 400, 200_000, seed=6)
    for level in (0.95, 0.97, 0.99):
        dH = DISC * np.maximum(SH - S, 0) * (mH <= S * level)
        dB = DISC * np.maximum(SB - S, 0) * (mB <= S * level)
        se = np.hypot(dH.std(), dB.std()) / np.sqrt(len(dH))
        assert abs(dH.mean() - dB.mean()) < 4 * se


def test_discrete_monitoring_bias_is_explained_by_broadie_glasserman_kou():
    """A barrier monitored on n dates behaves like a continuous barrier shifted away by exp(-0.5826 sigma sqrt(dt))."""
    sig, n = 0.137642, 400
    van = bs_call_price(S, S, T, R, sig, Q)
    m, ST = simulate_GBM(S, sig, R, Q, T, n, 300_000, seed=7)
    for level in (0.97, 0.99):
        H = S * level
        mc = DISC * np.maximum(ST - S, 0) * (m <= H)
        H_eff = H * np.exp(-0.5826 * sig * np.sqrt(T / n))
        predicted = van - bs_down_and_out_call(S, S, H_eff, T, R, sig, Q)
        assert abs(mc.mean() - predicted) < 4 * mc.std() / np.sqrt(len(mc))
