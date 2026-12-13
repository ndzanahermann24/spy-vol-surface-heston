# Data folder

The notebook downloads a **live** option chain from Yahoo Finance (`yfinance`). The chain changes every day and
expired contracts disappear, so a re-run on another day gives different numbers. To make an analysis
reproducible, freeze the data once, while you are online, with the "save snapshot" cell (PATCH 2) of
`docs/notebook_patch_cells.py`:

| File | Content |
|---|---|
| `calls_maturite1.csv` | filtered call table of maturity 1 (strike, bid, ask, mid price, moneyness, implied vol), with its original index |
| `parametres.json` | snapshot date, maturity, days to maturity, spot, risk-free rate `r`, dividend yield `q` |

The offline mode (PATCH 3) reloads these two files with `float_precision="round_trip"`, which restores the floats
bit for bit (the default CSV reader of pandas perturbs some values by about 1e-15, enough to change the last
digits of an SVI calibration).

Notes

* Nothing in `experiments/` or `tests/` needs these files: they only use `config/reference_params.json`,
  which stores the parameters printed by the notebook on the snapshot of 2026-09-28.
* The raw chains are **not** committed. Yahoo Finance data is meant for personal use: check its terms before
  publishing any extract of it.
