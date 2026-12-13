import numpy as np
import pytest

from src.svi import calibrate_svi, svi_total_variance

TRUE = dict(a=0.001, b=0.03, rho=-0.7, m=-0.02, sigma=0.06)


def test_minimum_formula():
    k = np.linspace(-0.5, 0.5, 400001)
    w = svi_total_variance(k, **TRUE)
    k_star = TRUE["m"] - TRUE["rho"] * TRUE["sigma"] / np.sqrt(1 - TRUE["rho"] ** 2)
    w_min = TRUE["a"] + TRUE["b"] * TRUE["sigma"] * np.sqrt(1 - TRUE["rho"] ** 2)
    assert w.min() == pytest.approx(w_min, abs=1e-9)
    assert k[np.argmin(w)] == pytest.approx(k_star, abs=2e-5)


def test_wing_slopes():
    b, rho = TRUE["b"], TRUE["rho"]
    k = np.array([50.0, 60.0])
    assert (np.diff(svi_total_variance(k, **TRUE)) / np.diff(k))[0] == pytest.approx(b * (1 + rho), rel=1e-3)
    k = np.array([-60.0, -50.0])
    assert (np.diff(svi_total_variance(k, **TRUE)) / np.diff(k))[0] == pytest.approx(-b * (1 - rho), rel=1e-3)


def test_calibration_recovers_parameters_without_noise():
    k = np.linspace(-0.1067, 0.09, 147)
    w = svi_total_variance(k, **TRUE)
    params, _ = calibrate_svi(k, w)
    assert params == pytest.approx([TRUE[n] for n in ("a", "b", "rho", "m", "sigma")], abs=2e-4)


def test_calibrated_curve_has_non_negative_variance():
    rng = np.random.default_rng(0)
    k = np.linspace(-0.1067, 0.09, 147)
    w = svi_total_variance(k, **TRUE) + rng.normal(0, 2e-5, k.size)
    a, b, rho, m, sigma = calibrate_svi(k, w)[0]
    assert a + b * sigma * np.sqrt(1 - rho**2) >= 0
