#!/usr/bin/env bash
# Runs every experiment and stores its console output in results/ (figures go to figures/).
# Expected total run time: about 15-20 minutes on a laptop. Set QUICK=1 for a faster, noisier run of experiment 04.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../results ../figures
python - << 'PY' > ../results/environment.txt
import platform, numpy, scipy
print("python", platform.python_version(), "| numpy", numpy.__version__, "| scipy", scipy.__version__)
PY
for script in 00_bid_ask_intervals 01_euler_vs_qe 02_barrier_vs_black_scholes 03_delta 04_kappa_profile_and_model_risk \
              05_identifiability_synthetic 06_optimizer_comparison 07_bs_limit_check 08_heston_parameter_effects \
              09_heston_bs_limit_price 10_svi_optimizer_pitfalls 11_dividend_sensitivity 12_fitted_parameters_diagnostics; do
  echo ">>> $script"
  python "$script.py" | tee "../results/$script.txt"
done
