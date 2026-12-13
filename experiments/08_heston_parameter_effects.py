"""Experiment 08 - What do rho and sigma_v do to the smile? (Heston parameter effects)

Baseline: v0 = theta = 0.0225 (15 % volatility), kappa = 2, maturity 32 days. Only rho and sigma_v change.
Implied volatilities (in %) are obtained by pricing calls with the semi-closed form and inverting Black-Scholes.
"""
import numpy as np
from common import FIG_DIR, Q, R, SPOT, T1, setup_matplotlib

from src.black_scholes import implied_vol
from src.heston import heston_call_prices_fast

V0 = THETA = 0.0225
KAPPA = 2.0
SCENARIOS = [("rho = 0, sigma_v ~ 0 (Black-Scholes limit)", 0.0, 0.0005),
             ("rho = 0, sigma_v = 0.8", 0.0, 0.8),
             ("rho = -0.7, sigma_v = 0.8", -0.7, 0.8),
             ("rho = -0.7, sigma_v = 0.2", -0.7, 0.2),
             ("rho = +0.7, sigma_v = 0.8", 0.7, 0.8)]


def smile(rho, sigma_v, moneyness):
    strikes = SPOT * np.asarray(moneyness)
    prices = heston_call_prices_fast(strikes, SPOT, V0, KAPPA, THETA, sigma_v, rho, R, Q, T1)
    return np.array([implied_vol(p, SPOT, K, T1, R, Q) for p, K in zip(prices, strikes)]) * 100


table_points = [0.90, 0.95, 1.00, 1.05, 1.10]
print(f"{'scenario':<46}" + "".join(f"K/S={m:.2f}".rjust(10) for m in table_points) + "   (implied vols in %)")
for name, rho, sv in SCENARIOS:
    print(f"{name:<46}" + "".join(f"{v:>10.2f}" for v in smile(rho, sv, table_points)))

plt = setup_matplotlib()
fig, ax = plt.subplots(figsize=(7, 4.2))
grid = np.linspace(0.90, 1.10, 41)
for name, rho, sv in SCENARIOS:
    ax.plot(grid, smile(rho, sv, grid), label=name)
ax.set_xlabel("Moneyness K / S")
ax.set_ylabel("Implied volatility (%)")
ax.set_title("Heston smiles: rho sets the tilt, sigma_v the amplitude")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/heston_parameter_effects.png")
print("\nfigure saved: figures/heston_parameter_effects.png")
