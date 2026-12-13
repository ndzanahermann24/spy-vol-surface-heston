# Beyond Black-Scholes: volatility smile calibration (SVI, Heston) and barrier option pricing on SPY

> Black-Scholes assumes one volatility for every strike. Real option prices do not. This project **measures** that
> failure on SPY options, **describes** the observed smile with SVI, **explains** it with the Heston stochastic
> volatility model (calibrated on one and on two maturities), and then asks the question that matters for a
> trading desk: *what does the choice of model change for a product that depends on the whole price path?*
> The product is a down-and-out barrier call, priced by Monte Carlo with Andersen's QE scheme, and compared with
> Black-Scholes at **matched** vanilla prices, across barrier levels, for prices, hedge ratios (Delta) and
> parameter uncertainty.

The code is in Python (NumPy, SciPy, pandas). Every number quoted below comes either from the notebook
(real SPY data, snapshot of **2026-09-28**) or from a script in [`experiments/`](experiments/) whose console
output is stored in [`results/`](results/). Nothing is hand-typed from memory.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Research question and project design](#2-research-question-and-project-design)
3. [Notation](#3-notation)
4. [Step 1: data and preprocessing](#4-step-1-data-and-preprocessing)
5. [Step 2: from prices to implied volatilities](#5-step-2-from-prices-to-implied-volatilities)
6. [Step 3: the smile, or why one volatility is not enough](#6-step-3-the-smile-or-why-one-volatility-is-not-enough)
7. [Step 4: SVI, a smooth description of one smile](#7-step-4-svi-a-smooth-description-of-one-smile)
8. [Step 5: Heston, a model that explains the smile](#8-step-5-heston-a-model-that-explains-the-smile)
9. [Step 6: Monte Carlo pricing of a path-dependent product](#9-step-6-monte-carlo-pricing-of-a-path-dependent-product)
10. [Conclusions](#10-conclusions)
11. [Limitations and next steps](#11-limitations-and-next-steps)
12. [Pitfalls met along the way](#12-pitfalls-met-along-the-way)
13. [Repository structure and reproduction](#13-repository-structure-and-reproduction)
14. [References](#14-references)

---

## 1. Summary of findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **Black-Scholes is rejected by the data.** The implied volatility of 147 SPY calls (32 days) runs from about 11.5 % to about 25.7 % across moneyness 0.90 to 1.10. Quote noise cannot explain it: the volatilities compatible with the bid-ask quotes of strikes 690 and 840 are [18.3 %, 29.8 %] and [13.15 %, 13.30 %], which do not overlap (gap of 5.0 vol points). | Sections 6, [`results/00`](results/00_bid_ask_intervals.txt) |
| 2 | **SVI describes one smile well; Heston describes it with a model.** On maturity 1: RMSE 0.503 (SVI) against 0.659 (Heston) vol points, worst error 1.29 against 1.79, but a *lower median error for Heston* (0.262 against 0.381). The two models have different error profiles, so no single criterion declares a winner. | Sections 7 and 8.5 |
| 3 | **One Heston parameter set explains two maturities at no cost on the first.** Joint calibration on 32 and 63 days: RMSE 0.659 on maturity 1 (identical to the single-maturity fit) and 0.120 on maturity 2. | Section 8.7 |
| 4 | **The Heston parameters are not individually reliable.** $\kappa$ sits on its upper bound (20), $\sigma_v \approx 2.4$, the Feller condition is violated. On a smoothed copy of the smile, the RMSE moves by only 0.14 vol point while $\kappa$ varies by a factor 160. Only $\rho$ ($\approx -0.64$, stable between $-0.61$ and $-0.69$) and the average variance over the option life are well determined. | Section 8.6, [`results/04`](results/04_kappa_profile_and_model_risk.txt) |
| 5 | **A naive Euler scheme is unusable here; QE is not.** With the calibrated parameters, full-truncation Euler overprices an at-the-money call by 0.58 (about 4 %) *even with 5000 time steps*, while QE is inside the Monte Carlo noise from 20 steps. | Section 9.3, [`results/01`](results/01_euler_vs_qe.txt) |
| 6 | **For a barrier option, the model matters, and it matters most at intermediate distances.** With Black-Scholes matched to the Heston price of the plain call, the Heston barrier is cheaper by 0.07 % (barrier at 85 % of spot), 0.65 % (90 %), 5.5 % (95 %), and **about 9.8 % at 97 % and 98 %**. | Section 9.7, [`results/02`](results/02_barrier_vs_black_scholes.txt) |
| 7 | **The hedge ratio depends on the model even when prices coincide.** The Delta of an at-the-money plain call is 0.662 under Heston and 0.534 under Black-Scholes at the *same* price. Depending on how the volatility is assumed to move with the spot, the same option has Deltas from 0.42 to 0.66. Without market data on how the smile actually moves, none of them can be declared correct. | Section 9.9, [`results/03`](results/03_delta.txt) |
| 8 | **Parameter uncertainty is a risk of its own.** Five parameter sets that fit the smile within 0.62 to 0.73 vol points, with the same at-the-money volatility and the same plain-call Delta, give barrier discounts that differ by 15 % (barrier at 97 %) to 39 % (barrier at 90 %). | Section 9.10, [`results/04`](results/04_kappa_profile_and_model_risk.txt) |

What the project does **not** show: that Heston prices the barrier *better* than Black-Scholes. There is no market
price for this barrier, so the comparison measures the *difference* between models, not which one is right
(see [section 11](#11-limitations-and-next-steps)).

---

## 2. Research question and project design

**Question.** Black-Scholes (BS) prices an option with a single, constant volatility $\sigma$. The options market
quotes a different implied volatility at every strike (the *smile*). If that is so, what is the cost, in price and in
hedging, of using a model that cannot represent the smile, specifically for products whose payoff depends on the
path of the underlying and not only on its final value?

**Why a barrier option.** For a plain call, BS can always "cheat": choose the volatility that reproduces the
market price of that call. For a barrier option the payoff depends on the probability that the underlying
*touches a level* before maturity, which no single plain-option price determines. Two models that agree on all
plain calls can disagree on barriers. A down-and-out call makes that disagreement visible.

**Design.** Each step answers a question left open by the previous one.

```mermaid
flowchart LR
    A["1. Data<br/>SPY option chain"] --> B["2. Implied volatility<br/>prices in the unit of BS"]
    B --> C["3. The smile<br/>test of the flat-vol hypothesis"]
    C --> D["4. SVI<br/>smooth, compact description"]
    D --> E["5. Heston<br/>explanation, dynamics,<br/>1 then 2 maturities"]
    E --> F["6. Monte Carlo<br/>barrier option: price,<br/>Delta, model risk"]
    F --> G["7. Reproducible package"]
```

| Step | Question it answers | Why the next step is needed |
|---|---|---|
| 1. Data | What prices does the market quote? | Dollar prices of different strikes are not comparable with each other. |
| 2. Implied volatility | What volatility does each price imply in BS? | If BS were right, the implied volatilities would be equal. |
| 3. The smile | Are they equal? | They are not. We now need a smooth description, and then an explanation. |
| 4. SVI | Can the observed smile be summarized by a smooth curve with 5 numbers? | SVI describes one maturity at one instant; it says nothing about how prices *move*. |
| 5. Heston | Can a model with dynamics reproduce the smile, with one parameter set for several maturities? | A dynamic model can price path-dependent products, but it needs a simulator. |
| 6. Monte Carlo | What does the model change for a barrier option, its Delta, and its parameter uncertainty? | Findings must be packaged so that they can be re-run and audited. |
| 7. Package | Can someone else reproduce all of this? | |

The project was developed in a notebook ([`notebook.ipynb`](notebook.ipynb), written in French, my working
language at the time) and then consolidated into a tested package (`src/`), plus reproducible experiments for the
analyses that go beyond the notebook. The README, the code, the tests and the experiments are in English.

---

## 3. Notation

| Symbol | Meaning |
|---|---|
| $S_0$, $K$, $T$ | spot price, strike, time to maturity in years (calendar days / 365) |
| $r$, $q$ | continuously compounded risk-free rate, continuous dividend yield |
| $F=S_0e^{(r-q)T}$ | forward price |
| $\sigma$ | Black-Scholes volatility (a number, in decimals: 0.20 = 20 %) |
| $\sigma_{\text{imp}}$ | implied volatility of an option |
| "vol point" | one percentage point of volatility (13 % to 14 % is +1 vol point) |
| $k=\ln(K/F)$ | log-moneyness; moneyness is $K/S_0$ |
| $w=\sigma_{\text{imp}}^2T$ | total implied variance |
| $N(\cdot)$, $\varphi(\cdot)$ | standard normal cdf and pdf (the Heston characteristic function is written $\phi$) |
| $\mathrm{Vega}$ | $\partial C/\partial\sigma$, dollars of option price per unit of volatility |
| $v_0,\kappa,\theta,\sigma_v,\rho$ | Heston parameters (section 8.1) |
| RMSE | $\sqrt{\text{mean}(e_i^2)}$ of the errors $e_i$, in vol points |

Prices are in US dollars per share and are given without a currency sign.

---

## 4. Step 1: data and preprocessing

**Goal.** Obtain real, tradeable option prices and the two market inputs of the pricing formulas ($r$ and $q$).

**Source.** `yfinance` (Yahoo Finance): the SPY option chain, the spot, the 13-week T-bill yield `^IRX` and the SPY
dividend history. Snapshot of **2026-09-28**. SPY was chosen for its liquidity.

**Pipeline** (notebook cells 0 to 5):

| Stage | Rule | Result |
|---|---|---|
| Maturity 1 | listed expiry closest to 30 days, within 20 to 60 days | **2026-10-30** (32 days) |
| Liquidity | keep calls with `volume > 0` | 229 calls |
| Moneyness window | keep $0.90 < K/S_0 < 1.10$ | **147 calls** |
| Price | $\text{mid}=(\text{bid}+\text{ask})/2$ | `mid_price` |
| Spot | last price | 765.61 |
| Risk-free rate | `^IRX` / 100 (the series is quoted in percent) | about 4.06 % |
| Dividend yield | trailing-12-month dividends / spot | $q$ = 0.9905 % |

**Why these choices.**

* **Mid price, not `lastPrice`.** The last trade can be hours old; bid and ask are live quotes. An early version
  of the pipeline that used `lastPrice` produced `NaN` implied vols on some deep in-the-money strikes; switching to
  the mid price removed them.
* **Moneyness window.** Far from the money the Vega is tiny, so a one-cent price tick moves the implied vol a lot.
  From the 10 quoted rows of the notebook: one cent of price is worth 0.03 vol point at strike 690 but 0.15 vol
  point at strike 840 ([`results/00`](results/00_bid_ask_intervals.txt)). In an earlier run with a wider window, the wings
  produced implied vols around 45 %, which are numerical artefacts, not information.
* **Units of `^IRX`.** The series is quoted in percent; dividing by 100 matters (a rate of 4.06 instead of 0.0406
  makes every price absurd).
* **Dividend yield from the dividend history.** The `dividendYield` field returned by Yahoo had inconsistent
  units, so $q$ is rebuilt from the actual payments of the last 12 months.
* **A convention, not a measurement.** SPY goes ex-dividend on the third Friday of March, June, September and
  December. The next one (expected around 18 December 2026) falls *after* both maturities used here, so no dividend is actually
  paid during the life of these options. The continuous yield $q$ is a modelling convention. It shifts the whole
  smile up by about 0.6 vol point on average (0.4 at the money, up to 1.8 at deep in-the-money strikes) and creates
  no `NaN` ([`results/11`](results/11_dividend_sensitivity.txt), on a smoothed smile).
* **American-style options.** SPY options are American. Only calls are used. For a call, early exercise is never
  optimal when no dividend is paid before maturity, so treating these options as European is justified here.

**Second maturity** (used in section 8.7): closest to 60 days within 45 to 90 days, **2026-11-30** (63 days),
97 calls kept with $0.95 < K/S_0 < 1.10$ (note that this window is narrower than for maturity 1; see
[limitations](#11-limitations-and-next-steps)).

**Reproducibility of the data.** The chain is live and changes daily, so re-running the notebook another day gives
different numbers. [`docs/notebook_patch_cells.py`](docs/notebook_patch_cells.py) contains cells that freeze the data
in `data/` (and reload it bit for bit), and a consistency check that detects when notebook variables come from
different snapshots. See [`data/README.md`](data/README.md).

---

## 5. Step 2: from prices to implied volatilities

**Transition.** Step 1 gave dollar prices: 79.34 for the call struck at 690 and 0.115 for the call struck at 840.
They cannot be compared: 77.40 of the first price is purely mechanical (the discounted intrinsic value), and only
1.95 (2.5 % of the price) depends on volatility. To test the hypothesis "one volatility for all strikes", each price
must be expressed in the unit in which BS makes its prediction: **volatility**.

### 5.1 The Black-Scholes-Merton formula

Under BS, $S_T=F\exp\!\big(-\tfrac12\sigma^2T+\sigma\sqrt T\,Z\big)$ with $Z\sim\mathcal N(0,1)$, and the call price is the
discounted risk-neutral expectation of the payoff, $C=e^{-rT}\,\mathbb E[(S_T-K)^+]$. The payoff is positive iff
$Z>-d_2$, where $d_2=\frac{\ln(F/K)-\frac12\sigma^2T}{\sigma\sqrt T}$. Splitting the expectation and completing the
square in the Gaussian integral ($e^{-\sigma^2T/2+\sigma\sqrt T z}\varphi(z)=\varphi(z-\sigma\sqrt T)$) gives

$$C=S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2),\qquad d_1=\frac{\ln(S_0/K)+\big(r-q+\tfrac12\sigma^2\big)T}{\sigma\sqrt T},\quad d_2=d_1-\sigma\sqrt T .$$

$N(d_2)$ is the risk-neutral probability of finishing in the money. (The derivation is checked numerically in
[`tests/test_black_scholes.py`](tests/test_black_scholes.py): the direct integral of
$e^{-rT}\mathbb E[(S_T-K)^+]$ and the closed form agree to $10^{-6}$.)

### 5.2 Inverting the formula

The **implied volatility** of an observed price is the $\sigma$ for which BS reproduces it. There is no closed form
($\sigma$ is buried inside $d_1$, $d_2$ and $N(\cdot)$), so it is found numerically:

* The BS price is increasing in $\sigma$ (Vega $=S_0e^{-qT}\varphi(d_1)\sqrt T>0$), from the **floor**
  $\max(S_0e^{-qT}-Ke^{-rT},0)$ as $\sigma\to0$ to the **cap** $S_0e^{-qT}$ as $\sigma\to\infty$.
  A price strictly between the two therefore has **exactly one** implied volatility; a price outside has none.
* **Brent's method** finds the root of $C_{BS}(\sigma)-C_{\text{market}}$ on a bracket $[10^{-6},5]$. It combines
  bisection (safe) with interpolation (fast) and cannot leave the bracket, unlike Newton's method, which divides by
  the Vega and becomes unstable precisely where the Vega is tiny (wings).
* If no sign change exists in the bracket, the function returns `NaN` instead of crashing, so a single aberrant quote
  cannot stop the whole table.

Code: [`src/black_scholes.py`](src/black_scholes.py) (`bs_call_price`, `bs_vega`, `implied_vol`).

### 5.3 Validation and result

* **Round trip**: price an option with a known 20 % volatility, recover it: 0.2 to $10^{-15}$
  ([`tests/test_black_scholes.py`](tests/test_black_scholes.py)).
* Outside the no-arbitrage bounds (price below the floor, price equal to 0, price above the spot), the function
  returns `NaN`, as tested.
* **Real data**: 147 of 147 implied volatilities computed. For example, strike 690 (mid 79.34) gives 25.48 %,
  and strike 840 (mid 0.115) gives 13.23 %.

**Takeaway.** The column `implied_vol` is now expressed in BS's own unit. If BS were right, it would be constant.
It runs from 25.5 % to 13.2 % between these two strikes.

---

## 6. Step 3: the smile, or why one volatility is not enough

**Transition.** Step 2 produced one number per option, in the unit of BS. BS predicts a *horizontal line*: the same
volatility at every strike. Step 3 simply looks at the data against that prediction.

<p align="center">
  <img src="figures/notebook/01_smile_market.png" width="560" alt="Implied volatility of SPY calls against moneyness">
</p>
<p align="center"><em>Figure 1. Implied volatility of the 147 SPY calls (maturity 2026-10-30) against moneyness K/S.
Figure exported from the notebook (axis labels in French: "Volatilité implicite" = implied volatility).</em></p>

**What the data show** (values read on the figure are approximate; the two printed ones are exact):

* about 25.7 % at moneyness 0.90, falling almost continuously to a minimum of about 11.5 % near 1.05, then rising
  slightly to 13.23 % at 1.097 (strike 840);
* about 13.7 % at the money.

This asymmetric shape, with high volatilities at low strikes, is the **skew** typical of equity indices (the word
"smile" is used generically). Two classical explanations (not tested here): strong demand for downside protection, and
the *leverage effect* (volatility tends to rise when prices fall), which is exactly what the correlation parameter
$\rho<0$ of Heston will encode in step 5.

### 6.1 Is it noise? A test with the bid-ask intervals

An objection: prices are imprecise, so the variation might be measurement noise. Each option has a bid and an ask;
the "true" price lies between them, so the "true" volatility lies in the interval $[\sigma_{\text{imp}}(\text{bid}),\sigma_{\text{imp}}(\text{ask})]$.
If a single $\sigma$ existed, it would have to belong to *every* such interval.

| Strike | Bid | Ask | $\sigma_{\text{imp}}$(bid) | $\sigma_{\text{imp}}$(mid) | $\sigma_{\text{imp}}$(ask) | Width (vol points) |
|---|---|---|---|---|---|---|
| 690 | 77.76 | 80.92 | 18.32 % | 25.48 % | 29.81 % | 11.49 |
| 691 | 76.71 | 80.28 | 17.66 % | 25.68 % | 30.35 % | 12.70 |
| 692 | 75.82 | 78.98 | 18.30 % | 25.11 % | 29.34 % | 11.04 |
| 693 | 74.85 | 78.01 | 18.27 % | 24.92 % | 29.11 % | 10.84 |
| 694 | 73.81 | 77.38 | 17.74 % | 25.13 % | 29.65 % | 11.91 |
| 832 | 0.16 | 0.17 | 12.56 % | 12.61 % | 12.66 % | 0.11 |
| 833 | 0.15 | 0.16 | 12.60 % | 12.66 % | 12.72 % | 0.11 |
| 834 | 0.14 | 0.15 | 12.64 % | 12.70 % | 12.76 % | 0.12 |
| 835 | 0.14 | 0.15 | 12.80 % | 12.86 % | 12.92 % | 0.12 |
| 840 | 0.11 | 0.12 | 13.15 % | 13.23 % | 13.30 % | 0.15 |

Strike 690 is compatible only with volatilities in **[18.32 %, 29.81 %]** and strike 840 only with
**[13.15 %, 13.30 %]**. The two intervals **do not overlap**: even in the case most favourable to BS (18.32 % on the left,
13.30 % on the right) 5.02 vol points remain. No single volatility is compatible with both quotes, so the smile is not
a measurement artefact ([`experiments/00_bid_ask_intervals.py`](experiments/00_bid_ask_intervals.py)).

A caveat that shaped this argument: the *median* bid-ask width of the 147 options is only 0.149 vol point, but the
width varies by a factor of about 100 between the wings (11 to 12 points on the left, 0.1 on the right), so a
comparison against the median would be misleading. The overlap test does not have this problem.

**Two small steps** are visible around K/S = 0.943 and 0.96 (the curve drops by 1.5 to 2 points between neighbouring
strikes). They lie in the wing where quotes are imprecise, and are most likely unreliable quotes (a hypothesis, not
verified). They are small against the overall shape and are smoothed out by the fit of step 4.

**Takeaway.** On real data, the hypothesis "one volatility for all strikes" fails: each strike needs its own
volatility. This is the first result of the project. It calls for a *smooth, compact description* of the smile.

---

## 7. Step 4: SVI, a smooth description of one smile

**Transition.** The 147 points show the shape but are noisy, exist only at the quoted strikes, and are not compact.
We want (i) a smooth curve that is not dragged by a few doubtful quotes, (ii) the volatility at *any* strike, (iii) a
description by a few numbers, and (iv) a yardstick: when Heston fits the smile in step 5, we must know what a free
smooth curve could do at best. SVI provides all four. It *describes* the smile; it does not explain it.

### 7.1 Two changes of variable

* **Log-moneyness** $k=\ln(K/F)$. The logarithm treats a rise and a fall of 10 % symmetrically, and the forward
  $F$ (not the spot) is the natural centre: $k=0$ means "strike at the level the market expects on average". On the
  data, $k\in[-0.1067,\,0.0900]$.
* **Total variance** $w=\sigma_{\text{imp}}^2T$, the variance accumulated up to maturity. Variance adds up over
  time, so $w$ grows naturally with $T$, which will allow maturities to be compared and calendar arbitrage to be
  tested (step 5). On the data, $w$ lies between about 0.0012 and 0.0058.

### 7.2 The raw SVI parametrisation (Gatheral, 2004)

$$w(k)=a+b\Big(\rho\,(k-m)+\sqrt{(k-m)^2+\sigma^2}\Big)$$

| Parameter | Role |
|---|---|
| $a$ | vertical shift (level of the curve) |
| $b$ | overall slope of the wings |
| $\rho\in(-1,1)$ | tilt: negative means a steeper left wing |
| $m$ | horizontal shift |
| $\sigma>0$ | smoothing of the vertex (sharp when small). **It is not a volatility**, despite the name. |

**Geometry.** The curve is a hyperbola. For $\lvert k-m\rvert\gg\sigma$, $\sqrt{(k-m)^2+\sigma^2}\approx\lvert k-m\rvert$, so
the wings are asymptotically linear with slopes $b(1+\rho)$ on the right and $-b(1-\rho)$ on the left. Setting the
derivative $b\big(\rho+\frac{k-m}{\sqrt{(k-m)^2+\sigma^2}}\big)$ to zero gives the minimum

$$k^*=m-\frac{\rho\sigma}{\sqrt{1-\rho^2}},\qquad w_{\min}=a+b\sigma\sqrt{1-\rho^2}.$$

$w_{\min}\ge0$ is the positivity condition (a negative variance is meaningless); it is checked after every fit.

### 7.3 Calibration

Least squares on total variance, $\min\sum_i\big(w_{\text{SVI}}(k_i)-w_i\big)^2$, with the solver **L-BFGS-B** (a
quasi-Newton method with box bounds; Byrd et al., 1995) from a data-driven starting point
($a_0=\min w$, $b_0$ = mean slope of the cloud, $\rho_0=-0.5$, $m_0$ = the $k$ of the smallest $w$, $\sigma_0=0.05$).

| Parameter | Bounds |
|---|---|
| $a$ | $[0,\,2\max w]$ |
| $b$ | $[10^{-6},\,5]$ |
| $\rho$ | $[-0.999,\,0.999]$ |
| $m$ | $[k_{\min}-0.5,\,k_{\max}+0.5]$ |
| $\sigma$ | $[10^{-4},\,2]$ |

**A numerical trap.** Total variances are of order $10^{-3}$, so squared errors are of order $10^{-8}$, and the
default stopping rules of L-BFGS-B declare convergence far too early. The loss is therefore multiplied by $10^{6}$ and
the tolerances are tightened (`ftol=1e-18`, `gtol=1e-14`). On a synthetic smile with known parameters
([`experiments/10`](experiments/10_svi_optimizer_pitfalls.py)), the naive optimizer stops after 17 iterations with
$\rho=-0.501$ (essentially its starting value of $-0.5$; true value $-0.80$) and a 1.13 vol-point RMSE; the project's
version reaches 0.24. At such tolerances L-BFGS-B ends with the message `ABNORMAL`, which here only means that machine
precision was reached: another solver (`least_squares`) reaches the same objective value to six digits
([`experiments/06`](experiments/06_optimizer_comparison.py)).

### 7.4 Results on the real smile

| Parameter | Value | Reading |
|---|---|---|
| $a$ | 0.00000 | **on its lower bound** (see 7.5) |
| $b$ | 0.03583 | |
| $\rho$ | -0.8374 | strongly negative: steep left wing |
| $m$ | -0.0308 | |
| $\sigma$ | 0.0633 | rounded vertex |

Derived quantities ([`experiments/12`](experiments/12_fitted_parameters_diagnostics.py)):

* wing slopes: **+0.0058** on the right and **-0.0658** on the left, a left wing **11.3 times steeper** than the right,
  which is the skew of step 3 written with five numbers;
* minimum at $k^*=0.066$ ($K/S\approx1.071$), $w_{\min}=0.00124>0$, i.e. a volatility of 11.9 %;
* SVI volatility at $K=S$: 13.67 %.

<p align="center">
  <img src="figures/notebook/02_svi_fit_log_moneyness.png" width="540" alt="SVI fit in log-moneyness">
</p>
<p align="center"><em>Figure 2. SVI (red) against the market (blue), in log-moneyness. Exported from the notebook
(axis labels in French).</em></p>

The curve follows the left wing, passes through the middle of the two small steps, and is **too flat on the right**:
its minimum (11.9 % near $K/S=1.07$) lies above and to the right of the market's (about 11.5 % near 1.05), and it
stays near 12 % at $K/S=1.10$ where the market reaches 13.2 %. Error metrics are given in section 8.5, next to Heston's.

### 7.5 An open question: $a$ sits on its bound

The fitted $a$ is exactly the lower bound (0). A negative $a$ is admissible as long as $w_{\min}\ge0$. On a synthetic
smile whose true $a$ is negative, the bound $a\ge0$ pins $a$ at 0 and the other parameters compensate
($\rho=-0.910$ instead of $-0.80$, RMSE 0.241 vol point); relaxing the bound to $-0.01$ recovers $a=-0.0012$,
$\rho=-0.763$ and an RMSE of 0.176 ([`experiments/10`](experiments/10_svi_optimizer_pitfalls.py)). **This test has not
been run on the real data**: it is listed in [next steps](#11-limitations-and-next-steps).

**Takeaway.** SVI summarizes the smile of one maturity with five numbers and gives the *best a smooth curve can do*
(the yardstick for step 5). But it is a snapshot: it has no dynamics, so it cannot price a product that depends on
how the underlying moves. That requires a model of the price *and* of its volatility.

---

## 8. Step 5: Heston, a model that explains the smile

**Transition.** SVI is a snapshot of one smile. The goal of the project is to price a product that depends on the
*path* of the underlying, which requires a model of how the price *and* its volatility evolve. Heston (1993) makes
the variance itself random and correlated with the price. This step has four parts: the model and its pricer (8.1 to
8.3), the calibration (8.4), the evaluation against SVI and the market (8.5), and two stress tests of the central
promise "one parameter set explains the whole surface": identifiability (8.6) and a second maturity (8.7).

### 8.1 The model

Under the risk-neutral measure,

$$dS_t=(r-q)S_t\,dt+\sqrt{v_t}\,S_t\,dW^S_t,\qquad dv_t=\kappa(\theta-v_t)\,dt+\sigma_v\sqrt{v_t}\,dW^v_t,\qquad d\langle W^S,W^v\rangle_t=\rho\,dt .$$

$v_t$ is the instantaneous variance (the $\sigma^2$ of BS, now moving); $W^S,W^v$ are Brownian motions with
correlation $\rho$. The drift $\kappa(\theta-v_t)$ pulls the variance towards $\theta$; the term $\sigma_v\sqrt{v_t}\,dW^v_t$
shakes it, more when it is high. Taking expectations, $\mathbb E[v_t]=\theta+(v_0-\theta)e^{-\kappa t}$.

| Parameter | Meaning | Effect on the smile |
|---|---|---|
| $v_0$ | initial variance | level of short maturities |
| $\kappa$ | speed of mean reversion | how fast the level moves from $v_0$ to $\theta$ |
| $\theta$ | long-run variance | level of long maturities |
| $\sigma_v$ | volatility of the variance | **curvature** and amplitude of the smile |
| $\rho$ | spot / variance correlation | **tilt** (skew) |

<p align="center">
  <img src="figures/heston_parameter_effects.png" width="560" alt="Heston smiles for several rho and sigma_v">
</p>
<p align="center"><em>Figure 3. Heston implied smiles ($v_0=\theta=0.0225$, $\kappa=2$, $T$ = 32 days). Values in
<a href="results/08_heston_parameter_effects.txt">results/08</a>.</em></p>

With $\sigma_v\approx0$ the smile is flat (BS). With $\rho=0$ and $\sigma_v=0.8$ it is a symmetric U. With
$\rho=-0.7$ it tilts like an equity skew; $\rho=+0.7$ gives the mirror image. $\sigma_v$ sets the amplitude.
**Intuition for $\rho<0$ (leverage effect):** when the price falls, the variance tends to rise, so falls are more
violent than rises, the left tail is heavy and low strikes are expensive.

**Feller condition.** If $2\kappa\theta\ge\sigma_v^2$ the variance never touches zero (Feller, 1951). Otherwise it
touches zero from time to time. This does not affect the semi-closed pricing or the calibration below, but it
breaks naive simulation schemes (section 9.3).

### 8.2 Semi-closed-form pricing

There is no formula as simple as BS, but a *semi-closed* one with exactly the same shape as in step 2:

$$C=S_0e^{-qT}P_1-Ke^{-rT}P_2 ,$$

where $P_2$ is the risk-neutral probability that $S_T>K$ and $P_1$ the same probability under the measure that takes the
stock as numéraire ($N(d_1)$ and $N(d_2)$ of BS are replaced by $P_1$ and $P_2$). Both come from the **characteristic
function** $\phi(u)=\mathbb E[e^{iu\ln S_T}]$, which is explicit for Heston, by Gil-Pelaez inversion:

$$P_j=\frac12+\frac1\pi\int_0^\infty\mathrm{Re}\!\left[\frac{e^{-iu\ln K}\,\phi_j(u)}{iu}\right]du,\qquad \phi_2(u)=\phi(u),\quad \phi_1(u)=\frac{\phi(u-i)}{\phi(-i)},\quad \phi(-i)=\mathbb E[S_T]=F .$$

The characteristic function is $\phi(u)=\exp\big(C(u,T)+D(u,T)\,v_0+iu\ln S_0\big)$ with

$$d=\sqrt{(\rho\sigma_v iu-\kappa)^2+\sigma_v^2(iu+u^2)},\qquad g=\frac{\kappa-\rho\sigma_v iu-d}{\kappa-\rho\sigma_v iu+d},$$

$$C=iu(r-q)T+\frac{\kappa\theta}{\sigma_v^2}\Big[(\kappa-\rho\sigma_v iu-d)T-2\ln\frac{1-ge^{-dT}}{1-g}\Big],\qquad D=\frac{\kappa-\rho\sigma_v iu-d}{\sigma_v^2}\cdot\frac{1-e^{-dT}}{1-ge^{-dT}} .$$

(The derivation solves two Riccati equations; it is standard and not reproduced here.) The formulation above is the
numerically stable one of Albrecher, Mayer, Schoutens and Tistaert (2007), "The little Heston trap": the original
1993 form can jump between branches of the complex logarithm.

Two implementations in [`src/heston.py`](src/heston.py):

* `heston_call_price`: reference pricer, one strike at a time, adaptive quadrature to infinity (accurate, slow);
* `heston_call_prices_fast`: all strikes at once with an 800-node Gauss-Legendre rule on $[0,1000]$; the
  characteristic function is evaluated once on the nodes and reused for every strike. Calibration calls it thousands
  of times with about 150 strikes, which makes it tractable.

### 8.3 Validation of the pricer

| Test | Result | What it proves |
|---|---|---|
| $\phi(-i)$ against the forward | 767.6710822445505 on both sides | the distribution of $S_T$ is correctly normalized (martingale property) |
| Heston against BS when $\sigma_v\to0$ ($v_0=\theta$) | gap 0.6158, 0.1102, 0.0212, 0.0052, 0.0010 for $\sigma_v$ = 0.5, 0.1, 0.02, 0.005, 0.001 | Heston contains BS as a limit; the gap is proportional to $\sigma_v$ ([`experiments/09`](experiments/09_heston_bs_limit_price.py)) |
| Price within the no-arbitrage bounds | `True` | no gross arbitrage |
| Fast pricer against quadrature | max gap $3.2\times10^{-8}$ | the fast version is as accurate as the slow one |
| **Parameter recovery** | prices generated with $(v_0,\kappa,\theta,\sigma_v,\rho)=(0.015,3,0.03,0.6,-0.75)$ are calibrated and the same values are recovered to 4 decimals | the pricer and the calibrator are mechanically correct |

The first three are necessary conditions only; parameter recovery is the decisive one. Its limit: noise-free data
produced by the same model are the easiest case, so real data will be harder. The automated tests
([`tests/test_heston.py`](tests/test_heston.py)) also check that the Delta equals the derivative of the price and that a
joint calibration recovers known parameters on two maturities.

### 8.4 Calibration

**Objective.** With $\Theta=(v_0,\kappa,\theta,\sigma_v,\rho)$ and $e_i(\Theta)=\dfrac{C^{\text{Heston}}_i(\Theta)-C^{\text{mkt}}_i}{\mathrm{Vega}_i}$,

$$\hat\Theta=\arg\min_\Theta\sum_{i=1}^{147}e_i(\Theta)^2 .$$

There are 5 unknowns and 147 equations, so the market cannot be reproduced exactly: this is a least-squares
compromise. Dividing by the BS Vega (evaluated at the market implied volatility) is essential: one cent of error is
worth 0.03 vol point at strike 690 and 0.15 at strike 840, so raw price errors are not comparable. To first order
$C(\sigma_{\text{model}})-C(\sigma_{\text{mkt}})\approx\mathrm{Vega}\cdot(\sigma_{\text{model}}-\sigma_{\text{mkt}})$, hence
$e_i\approx$ the implied-volatility error, the unit in which the fit is judged, without inverting BS at every iteration.
The vega-weighted RMSE (0.666) and the exact RMSE obtained by inverting the model prices (0.659) differ by about 1 %.

**Bounds.**

| $v_0$ | $\kappa$ | $\theta$ | $\sigma_v$ | $\rho$ |
|---|---|---|---|---|
| $[10^{-4},1]$ | $[0.05,20]$ | $[10^{-4},1]$ | $[0.05,3]$ | $[-0.999,0.999]$ |

**Solver.** `scipy.optimize.least_squares` with its default method, **Trust Region Reflective** (Coleman and Li, 1996):
a local, gradient-based Gauss-Newton method with a trust region that respects the bounds. At each iteration it
estimates the Jacobian of the 147 residuals by finite differences (5 extra pricings), linearizes the residuals,
minimizes the linearized least-squares problem inside the trust region, and accepts or rejects the step by comparing
the real and the predicted decrease. Settings: `x_scale="jac"`, `max_nfev=100`, tolerances $10^{-8}$.
**Three starting points** are used (all with $v_0$ = the at-the-money variance; $(\kappa,\theta,\sigma_v,\rho)$ =
$(2,\ v_{\text{atm}},\ 0.5,\ -0.7)$, $(5,\ 1.5\,v_{\text{atm}},\ 1,\ -0.9)$, $(1,\ v_{\text{atm}},\ 0.3,\ -0.5)$) and the
solution with the lowest cost is kept: the problem is not convex, and a local method depends on its starting point.

**Why not L-BFGS-B, as for SVI?** On the same problem and starting point
([`experiments/06`](experiments/06_optimizer_comparison.py), smoothed smile):

| Method | Final RMSE | Pricer calls | Stop |
|---|---|---|---|
| `least_squares` TRF (project) | 0.661 | 96 | normal convergence |
| L-BFGS-B, default settings | **1.635** | 96 | stops after 7 iterations (`RELATIVE REDUCTION OF F <= FACTR*EPSMCH`), $\kappa$ barely moved from its start |
| L-BFGS-B, loss $\times10^6$ + tight tolerances | 0.661 | **2160** | `ABNORMAL` |

The tuned L-BFGS-B reaches the same cost but needs 22 times more pricer calls. `least_squares` sees the *vector* of
residuals and their Jacobian, so it gets curvature information for free (Gauss-Newton); L-BFGS-B sees one scalar and
rebuilds curvature step by step, which is slow when parameters compensate each other (section 8.6), and its stopping
rules depend on the scale of the loss. The reverse test on SVI gives the same objective with 72 residual evaluations
instead of 756 and no scaling trick: L-BFGS-B was kept for SVI by history rather than by necessity. These tests use a
smoothed smile, not the raw quotes, and the L-BFGS-B comparison on Heston starts from one point only.

### 8.5 Results on the real smile and comparison with SVI

| Parameter | Value | Reading |
|---|---|---|
| $v_0$ | 0.01836 | initial volatility 13.55 % |
| $\kappa$ | **20.00000** | **on its upper bound**; half-life $\ln2/\kappa=12.6$ days |
| $\theta$ | 0.03459 | long-run volatility 18.60 % |
| $\sigma_v$ | **2.43921** | very high (bound at 3, not reached) |
| $\rho$ | -0.6394 | the expected sign (leverage effect) |
| RMSE | 0.666 vol point | vega-weighted |
| Feller | $2\kappa\theta-\sigma_v^2=1.384-5.950=-4.566$ | **violated** |

<p align="center">
  <img src="figures/notebook/04_market_svi_heston.png" width="560" alt="Market, SVI and Heston">
</p>
<p align="center"><em>Figure 4. Market (blue), SVI (red) and calibrated Heston (green). Exported from the notebook
(axis labels in French).</em></p>

Errors in vol points (computed by inverting the Heston prices; notebook):

| | RMSE | Median error | Worst error |
|---|---|---|---|
| SVI | **0.503** | 0.381 | **1.285** |
| Heston | 0.659 | **0.262** | 1.793 |
| Median bid-ask width of the market | | 0.149 | |

**Which model is "better"? It depends on the criterion.** The RMSE squares errors and is dominated by the few large
ones; the median is the error of the "middle" option and ignores how large the worst ones are. A toy example shows how
they disagree: errors (0.3, 0.4, 0.4, 0.4, 0.5) give median 0.40 and RMSE 0.41, errors (0.1, 0.1, 0.2, 0.2, 1.6) give
median 0.20 and RMSE 0.73. Here, Heston is closer to the market on the central and right part (where most points
lie, hence the lower median) but misses the left tip by about 1.2 vol points (which probably explains the higher RMSE and worst error; the
location of the worst error has not been extracted), and, unlike SVI, follows the upturn of the right wing. The two are also not the same kind of object: SVI is a free
curve with five parameters *per maturity*, Heston five parameters that must also provide dynamics. A gap of 0.16 in RMSE
is, in part, the price of having dynamics. Comparing the errors with the bid-ask width must be done wing by wing, not
with the global median (section 6.1).

**Reading the parameters.** $\rho\approx-0.64$ has the expected sign. $\kappa$ on its bound, $\sigma_v\approx2.4$ and a
violated Feller condition are warning signs that the model is pushed to its limits to fit this smile. The volatility
scale needs care: the *expected average* volatility over the 32 days is 16.41 %, but the model's at-the-money implied
volatility is 13.76 % (close to the market's). The difference is created by $\sigma_v$: with the other parameters fixed,
the at-the-money implied volatility is 16.41 % for $\sigma_v=0.05$, 15.81 % for 1, 14.40 % for 2 and 13.76 % for 2.44
([`experiments/12`](experiments/12_fitted_parameters_diagnostics.py)). The parameters are therefore *not* to be read
literally as "volatility starts at 13.6 % and climbs to 18.6 %".

### 8.6 What is identified? $\kappa$ on one maturity

Why does $\kappa$ stick to its bound? An experiment on a **smoothed copy of the smile** (rebuilt from the fitted SVI, so
without quote noise; [`experiments/04`](experiments/04_kappa_profile_and_model_risk.py)) imposes $\kappa$ and
re-calibrates the other four parameters. The free calibration on this copy reproduces the notebook regime
($\kappa=20$ on its bound, $\sigma_v=2.24$, $\rho=-0.643$, RMSE 0.661 against 0.666 on the real smile).

| $\kappa$ imposed | RMSE | $v_0$ | $\theta$ | $\sigma_v$ | $\rho$ | Expected average vol | ATM implied vol |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.741 | 0.00496 | 1.00000 (bound) | 1.602 | -0.691 | 16.26 % | 13.92 % |
| 2 | 0.733 | 0.00173 | 0.30127 | 1.765 | -0.688 | 16.28 % | 13.92 % |
| 5 | 0.719 | 0.00429 | 0.12133 | 1.825 | -0.679 | 16.30 % | 13.91 % |
| 10 | 0.698 | 0.00934 | 0.06120 | 1.949 | -0.665 | 16.33 % | 13.89 % |
| **20** | **0.661** | 0.02452 | 0.02890 | 2.240 | -0.643 | 16.38 % | 13.87 % |
| 40 | 0.619 | 0.08282 | 0.00582 | 2.984 | -0.617 | 16.47 % | 13.85 % |
| 80 | 0.605 | 0.19170 | 0.00010 (bound) | 5.504 | -0.611 | 16.55 % | 13.86 % |

<p align="center">
  <img src="figures/kappa_profile_model_risk.png" width="760" alt="Profile in kappa and model risk">
</p>
<p align="center"><em>Figure 5. Left: RMSE as $\kappa$ is imposed. Right: effect on barrier prices (section 9.10).</em></p>

1. **The fit barely changes**: the RMSE moves by 0.14 vol point while $\kappa$ varies by a factor 160 and $\theta$ from
   1.0 to 0.0001. The parameters compensate each other.
2. **What is determined** is the *expected average variance over the option's life*,
   $\theta+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa T}$ (a volatility of 16.3 to 16.6 % in every row), and the
   at-the-money volatility (13.85 to 13.92 %). The split between $v_0$, $\theta$ and $\kappa$ is not.
   $\rho$ is also stable ($-0.61$ to $-0.69$).
3. **There is no interior optimum in $\kappa$**: the fit keeps improving slowly as $\kappa$ grows, so the optimizer pushes
   it to its bound. Raising the bound would move the problem (at $\kappa=40$, $\sigma_v$ approaches its own bound; at
   $\kappa=80$, $\theta$ hits its lower bound). $\kappa=20$ is a boundary artefact, not a measurement of the speed of
   mean reversion: "reversion in 12.6 days" is not information about the market.

**Do more maturities cure it?** On a *synthetic* market that follows Heston exactly (true $\kappa=3$, $\theta=0.03$,
0.1 vol point of noise, three noise draws; [`experiments/05`](experiments/05_identifiability_synthetic.py)):

| Maturities used | Recovered $\kappa$ | Recovered $\theta$ (true 0.03) |
|---|---|---|
| 1 (32 d) | 18.4 / 7.7 / 3.8 | 0.0001 / 0.0153 / 0.0147 |
| 2 (32 d, 63 d) | 4.2 / 3.1 / 2.8 | 0.0276 / 0.0293 / 0.0309 |
| 4 (32, 63, 182, 365 d) | 3.1 / 3.0 / 2.9 | 0.0299 / 0.0298 / 0.0301 |

With one maturity the recovery is unstable (one draw collapses to $\theta$ on its lower bound); with two it is
approximately right; with four it is precise. Real data behave differently (next section).

### 8.7 Two maturities: one parameter set for the whole surface

**Transition.** Heston's promise is that *one* parameter set explains several maturities. Adding a second maturity
tests it, and may also help identify $v_0$, $\theta$, $\kappa$.

* **Second maturity**: 2026-11-30 (63 days), 97 calls, volatilities computed with the same pipeline and a forward
  $F_i$ specific to each maturity.
* **SVI on maturity 2**: $a=0$, $b=0.04113$, $\rho=-0.6515$, $m=0.0126$, $\sigma=0.0737$; $w_{\min}=0.002301>0$ (left
  wing 4.7 times steeper than the right, against 11.3 for maturity 1).
* **No calendar arbitrage.** At fixed $k$, total variance cannot decrease with maturity, $w(k,T_2)\ge w(k,T_1)$ for
  $T_2>T_1$; otherwise the forward variance $\frac{w_2-w_1}{T_2-T_1}$ would be negative and a calendar spread would be
  a sure gain (Gatheral and Jacquier, 2014). Two SVI curves calibrated separately do not guarantee it, so it is
  checked on the common range of $k$: **satisfied everywhere**, minimum gap 0.00105. (A model-based surface such as
  Heston's is arbitrage-free by construction, as long as the pricer is accurate.)
* **Joint objective.** The residual vectors of the two maturities are concatenated and a *single* $\Theta$ is fitted
  (`calibrate_heston_multi`): $\sum_{j=1}^2\sum_ie_{j,i}(\Theta)^2$. A maturity weighs in proportion to its number of
  options (147 against 97). The notebook uses a lighter quadrature (400 nodes, $u_{\max}=500$) and two starting points.

| | Single maturity | Joint calibration |
|---|---|---|
| $v_0$ | 0.01836 | 0.02243 |
| $\kappa$ | 20 (bound) | 20 (bound) |
| $\theta$ | 0.03459 | 0.03102 |
| $\sigma_v$ | 2.43921 | 2.38451 |
| $\rho$ | -0.6394 | -0.6410 |
| Feller quantity | -4.566 | -4.445 |

| Errors (vol points) | RMSE | Median | Worst | Median bid-ask width |
|---|---|---|---|---|
| **Maturity 1**, Heston, joint | 0.659 | 0.257 | 1.782 | 0.149 |
| Maturity 1, Heston, single | 0.659 | 0.262 | 1.793 | |
| Maturity 1, SVI | 0.503 | 0.381 | 1.285 | |
| **Maturity 2**, Heston, joint | 0.120 | 0.062 | 0.359 | 0.053 |
| Maturity 2, SVI | 0.012 | 0.005 | 0.056 | |

<p align="center">
  <img src="figures/notebook/05_two_maturities_joint_heston.png" width="760" alt="Two maturities: market, SVI, joint Heston">
</p>
<p align="center"><em>Figure 6. Left: maturity 1. Right: maturity 2. Market (blue), SVI fitted per maturity (red), Heston
with one common parameter set (green). Exported from the notebook (axis labels in French).</em></p>

**Findings.**

1. **Sharing parameters with maturity 2 costs nothing on maturity 1**: the RMSE is 0.659 in both calibrations, and the
   same parameter set fits maturity 2 with a median error of 0.062 vol point, close to the market's median bid-ask width
   (0.053). This is the term-structure consistency test, passed at this horizon.
2. **The second maturity did not move the solution**: $\kappa$ is still on its bound and the other parameters are close
   to their single-maturity values.
3. **The pooled RMSE (0.524) must not be read as an improvement.** It averages a poorly fitted maturity (0.667 in the
   calibrator's vega-weighted measure) with a well fitted one (0.121).
4. SVI, fitted separately on each maturity, is about ten times better than Heston on maturity 2 (0.012 against 0.120).
   This is expected (five free parameters per maturity), and the near-perfect fit is probably also helped by a very
   smooth smile on a narrower moneyness window.

**Why did $\kappa$ not move?** The synthetic experiment above shows that on a market that follows Heston, two short
maturities are enough to recover $\kappa$. On the real smile they do not change anything. The most plausible reading is
that the *real* smile cannot be reproduced by Heston with moderate parameters, so that the optimizer stays in the same
extreme region whatever the number of maturities. This is a hypothesis, not a proof: other differences between the
synthetic and the real case are quote noise, the narrower window of maturity 2 and the number of options. Two tests
would separate them (see [next steps](#11-limitations-and-next-steps)).

**Takeaway.** Heston reproduces the *shape* of two smiles with one parameter set, at the cost of parameters that
cannot be interpreted one by one ($\kappa$, $\sigma_v$) and that violate Feller. What it gives in exchange is a
*dynamics*, which is what step 6 needs.

---

## 9. Step 6: Monte Carlo pricing of a path-dependent product

**Transition.** We now have a calibrated dynamic model (with the caveats of section 8). The project's question is
what the choice of model changes for a product that depends on the whole path. A plain call is a poor test: BS can
match its price with the right volatility. A **down-and-out call** is a better one. This step covers the product (9.1),
the simulation method and its pitfalls (9.2 to 9.5), the fairness of the comparison with BS (9.6), the results (9.7 to
9.8), the hedge ratio (9.9) and the parameter uncertainty (9.10).

### 9.1 The product, and the quantity to compare

A **down-and-out call** with strike $K$ and barrier $B<S_0$ pays $(S_T-K)^+$ at maturity if the underlying never
touched $B$ before $T$, and nothing otherwise. The setting used throughout: $K=S_0=765.61$ (at the money), maturity
32 days, and $B$ = a percentage of the spot.

* **Why at the money.** It is the best-known and most liquid region of the smile, and it makes the
  comparison clean: BS gets the volatility that reproduces the Heston price of *the plain call with the same
  strike* (section 9.6), and that volatility depends on the strike because the smile is not flat. Other strikes were
  not tested.
* **Why a barrier below the strike.** A "down" barrier must be below the current price (otherwise it is touched at
  once); with $K=S_0$, below the spot means below the strike. It is also the textbook case with an exact BS formula
  (Reiner and Rubinstein, 1991), used as a reference for the BS side. Barriers above the strike were not tested.

Because the barrier payoff is the plain payoff times the indicator "not touched", it can be written

$$\underbrace{C_{\text{barrier}}}_{\text{price}}=C_{\text{plain}}-\underbrace{\mathbb E\big[e^{-rT}(S_T-K)^+\,\mathbf 1_{\{\text{barrier touched}\}}\big]}_{\text{discount}}.$$

The **discount** is what the barrier removes from the plain price. If two models share the same plain price, the
difference between their barrier prices is *exactly* the difference between their discounts. Comparing discounts is
also much less noisy than comparing prices, because the discount is computed on the same paths as the plain payoff.

### 9.2 Monte Carlo in brief

Simulate $N$ paths of the underlying under the risk-neutral measure, compute the discounted payoff on each, and
average: $\hat C=\frac1N\sum_i\text{payoff}_i$. By the law of large numbers $\hat C\to C$; by the central limit theorem the
error is $\sigma/\sqrt N$, giving a 95 % confidence interval $\pm1.96\,\hat\sigma/\sqrt N$. Quadrupling the paths halves
the error. The method needs *a way to simulate the paths*. Under BS there is an exact solution,
$S_{t+\Delta}=S_t\exp\big[(r-q-\tfrac12\sigma^2)\Delta+\sigma\sqrt\Delta Z\big]$. Under Heston there is none, so the time is
discretized and the choice of scheme decides whether the result is right.

### 9.3 Why a naive Euler scheme fails here

Euler advances each equation by freezing its coefficients over a small step $\Delta$:
$v_{t+\Delta}=v_t+\kappa(\theta-v_t)\Delta+\sigma_v\sqrt{v_t\Delta}\,Z^v$ (and a log-Euler step for the price, with
$Z^S=\rho Z^v+\sqrt{1-\rho^2}\,Z'$ to impose the correlation). The right-hand side can be negative, which makes
$\sqrt{v_t}$ meaningless, so the variance is floored at 0 ("full truncation"). That repair is harmless when the
variance rarely reaches 0. With the calibrated parameters (Feller violated by a wide margin, $\kappa=20$: the variance returns to its mean
in about 13 days and is pushed towards zero often) the repair distorts the law of $v$ at almost every step.

Measured against the semi-closed price of the at-the-money call, 13.4735 (200 000 paths; 95 % interval about
$\pm0.07$; [`experiments/01`](experiments/01_euler_vs_qe.py)):

| Scheme | Time steps | MC minus exact |
|---|---|---|
| Euler (full truncation) | 50 | +1.915 |
| | 300 | +1.198 |
| | 800 | +0.878 |
| | 2000 | +0.666 |
| | 5000 | **+0.577** (about 4 % of the price) |
| QE (Andersen) | 20 | -0.031 |
| | 50 | +0.028 |
| | 100 | +0.039 |
| | 200 | +0.029 |

<p align="center">
  <img src="figures/euler_vs_qe.png" width="540" alt="Euler versus QE">
</p>
<p align="center"><em>Figure 7. Bias of the two schemes against the number of time steps.</em></p>

The bias is not a step-size problem: it decreases slowly and is still large at 5000 steps.

**What the violated Feller condition affects.** The semi-closed pricing and the calibration are unaffected. The
Monte Carlo is: it is what makes a more careful scheme necessary. It also says something about the parameters: the
model is pushed to an extreme regime to fit the smile.

### 9.4 The QE scheme (Andersen, 2008)

Instead of *pushing* the variance with a formula that can go negative, QE *draws* it from a distribution that has the
exact conditional mean and variance. For the CIR variance process these are known: given $v_t$,

$$m=\theta+(v_t-\theta)e^{-\kappa\Delta},\qquad s^2=\frac{v_t\sigma_v^2e^{-\kappa\Delta}}{\kappa}\big(1-e^{-\kappa\Delta}\big)+\frac{\theta\sigma_v^2}{2\kappa}\big(1-e^{-\kappa\Delta}\big)^2,\qquad \psi=\frac{s^2}{m^2}.$$

$\psi$ measures how dispersed $v_{t+\Delta}$ is relative to its mean. With the threshold $\psi_c=1.5$:

* $\psi\le\psi_c$ (moderately dispersed): $v_{t+\Delta}=a\,(b+Z)^2$ with $Z\sim\mathcal N(0,1)$,
  $b^2=\frac2\psi-1+\sqrt{\frac2\psi}\sqrt{\frac2\psi-1}$ and $a=\frac{m}{1+b^2}$: a squared Gaussian, hence never negative, with moments
  $m$ and $s^2$;
* $\psi>\psi_c$ (very dispersed, mass near zero): $v_{t+\Delta}=0$ with probability $p=\frac{\psi-1}{\psi+1}$, otherwise
  an exponential tail $v=\frac1\beta\ln\frac{1-p}{1-U}$ with $\beta=\frac{1-p}{m}$, $U\sim\mathcal U(0,1)$: a point mass at zero
  (the variance really can sit at 0 when Feller is violated) plus a tail, again with moments $m$ and $s^2$.

The log-price uses a weighted combination of $v_t$ and $v_{t+\Delta}$ for $\int v\,dt$ (central weights $\gamma_1=\gamma_2=\tfrac12$):

$$\ln S_{t+\Delta}=\ln S_t+(r-q)\Delta+K_0+K_1v_t+K_2v_{t+\Delta}+\sqrt{K_3v_t+K_4v_{t+\Delta}}\;Z_S ,$$

with $K_0=-\frac{\rho\kappa\theta}{\sigma_v}\Delta$, $K_1=\gamma_1\Delta\big(\frac{\kappa\rho}{\sigma_v}-\frac12\big)-\frac\rho{\sigma_v}$,
$K_2=\gamma_2\Delta\big(\frac{\kappa\rho}{\sigma_v}-\frac12\big)+\frac\rho{\sigma_v}$, $K_3=\gamma_1\Delta(1-\rho^2)$ and $K_4=\gamma_2\Delta(1-\rho^2)$.
The correlation $\rho$ is absorbed in the drift terms, so $Z_S$ is drawn *independently* of the variance shock. No
martingale correction (QE-M) is applied; the discounted price is nevertheless a martingale to within Monte Carlo
error (tested). Code: [`src/monte_carlo.py`](src/monte_carlo.py); the whole loop is vectorized over the paths.

**Why it works.** The terminal law is right by construction after every step, for any step size, so a few dozen
steps are enough for quantities that depend on $S_T$ (table above). Barriers need more steps for another reason
(section 9.8): not the law of the variance, but how finely the *path* is observed.

### 9.5 Validation of the simulator

| Check | Reference | Result |
|---|---|---|
| Plain at-the-money call, 300 000 paths, 100 steps (notebook) | semi-closed Heston | MC 13.4918 ± 0.0574 against 13.4740: inside the interval |
| Table of section 9.3 | semi-closed Heston | QE inside the noise from 20 steps |
| Barrier machinery when $\sigma_v=0.02$, $v_0=\theta=\sigma^2$ (Heston must reduce to BS) | BS Monte Carlo and BS exact | agrees within noise (below) |
| $\mathbb E[S_T]$ under the calibrated parameters | forward | martingale test in [`tests/test_monte_carlo.py`](tests/test_monte_carlo.py) |

Barrier discount, Heston-QE with $\sigma_v=0.02$ against BS (800 monitoring dates, 300 000 paths;
[`experiments/07`](experiments/07_bs_limit_check.py)):

| Barrier | Heston-QE ($\sigma_v=0.02$) | BS Monte Carlo | BS exact (continuous monitoring) |
|---|---|---|---|
| 95 % | 0.0573 ± 0.0038 | 0.0546 ± 0.0036 | 0.0614 |
| 97 % | 0.9028 ± 0.0168 | 0.8816 ± 0.0165 | 0.9704 |
| 99 % | 6.2654 ± 0.0473 | 6.2363 ± 0.0474 | 6.6652 |

The two Monte Carlos agree; both lie below the continuous-monitoring value for a reason explained in 9.8.

**What is not validated.** The barrier under Heston *in the real regime* ($\kappa=20$, $\sigma_v=2.4$): there is no
independent reference (no closed form). Only the plain call has been validated in that regime.

### 9.6 A fair comparison with Black-Scholes: which volatility?

BS is a model of the price path, so it can price a barrier, by formula or by simulation. The real question is
*which volatility to give it*. The rule used: **the volatility for which BS reproduces exactly the Heston price of the
plain call with the same strike**, 13.76 % here (price 13.4735). Both models then agree on everything the market already
shows (the plain call), and any remaining difference on the barrier comes only from their *dynamics*.

The first version of the barrier cell in the notebook gave BS the market's at-the-money implied volatility (about
13.9 %, recovered from its printed results). That slightly exceeds 13.76 % (the Heston fit is a little below the market
at the money), and the 0.1 vol point inflates the BS plain price from 13.4735 to 13.5687, +0.095. In that run the gap
between the two barrier prices was 0.148 (13.4297 for Heston, 13.5781 for BS), of which about 0.095 is explained by this mismatch and
not by the dynamics. [`docs/notebook_patch_cells.py`](docs/notebook_patch_cells.py) contains the corrected cell.

### 9.7 Results across barrier levels

One strike, several barriers (400 000 paths, 800 monitoring dates, same monitoring for both models, plain price
13.4735; [`experiments/02`](experiments/02_barrier_vs_black_scholes.py)). The distance is measured in standard deviations of
the move over the option's life, $\sigma\sqrt T=4.08$ %.

| Barrier | Distance (std. dev.) | Discount BS | Discount Heston | Price BS | Price Heston | Gap (Heston cheaper) | Heston barrier touched |
|---|---|---|---|---|---|---|---|
| 85 % | 3.99 | 0.0000 | 0.0088 ± 0.0020 | 13.473 | 13.465 | 0.07 % (0.01) | 3.1 % |
| 90 % | 2.59 | 0.0000 | 0.0881 ± 0.0063 | 13.473 | 13.385 | 0.65 % (0.09) | 8.1 % |
| 92 % | 2.05 | 0.0001 | 0.2101 ± 0.0095 | 13.473 | 13.263 | 1.56 % (0.21) | 12.1 % |
| 95 % | 1.26 | 0.0535 ± 0.0031 | 0.7960 ± 0.0178 | 13.420 | 12.678 | 5.53 % (0.74) | 23.2 % |
| **97 %** | 0.75 | 0.8854 ± 0.0143 | 2.1218 ± 0.0273 | 12.588 | 11.352 | **9.82 %** (1.24) | 38.2 % |
| **98 %** | 0.50 | 2.5690 ± 0.0256 | 3.6390 ± 0.0340 | 10.905 | 9.835 | **9.81 %** (1.07) | 50.4 % |
| 99 % | 0.25 | 6.2104 ± 0.0409 | 6.5622 ± 0.0419 | 7.263 | 6.911 | 4.84 % (0.35) | 68.5 % |

<p align="center">
  <img src="figures/barrier_price_gap.png" width="540" alt="Price gap between Heston and Black-Scholes by barrier level">
</p>
<p align="center"><em>Figure 8. Barrier price gap (Heston cheaper than BS), as a percentage of the BS price.</em></p>

**Reading.**

* **Far barrier (85 to 92 %, beyond 2 standard deviations).** The gap is negligible to small. BS says the barrier is
  worth nothing; Heston gives it 9 cents at 90 %, because about 8 % of its paths touch it (the notebook measured 7.4 % under Heston
  against 0.8 % under BS).
* **Intermediate barrier (95 to 98 %, within about 1.3 standard deviations).** The gap is large, 5.5 to 9.8 % of the
  price, **about 1.2 on a price of 12 at 97 %**. The maximum is at 97 to 98 % (in dollars, at 97 %).
* **Barrier right at the money.** The gap must go back to zero: at $B=S_0$ the option is knocked out immediately
  and is worth 0 in every model, and far barriers also have a zero gap. So there is a maximum in between. The decline
  after 98 % is expected on this logic, but its exact shape is *not measured*: from 99 % on, monitoring on a finite
  grid distorts both models (9.8), and at 99.5 % the measured gap is even slightly negative, which is noise.
* The statement "the closer the barrier, the larger the gap" is therefore false.
* **Cause.** The calibrated Heston ($\rho<0$, very large $\sigma_v$) has a much heavier left tail: paths that fall
  3 to 10 % are far more frequent than under a constant volatility, so the barrier is touched more often.

**What this does not say.** It does not say that Heston is right and BS wrong. With no market price for the
barrier, the only claim is: *two models that agree on the plain call disagree on the barrier, by up to about 10 % of its
price at intermediate distances*. The notebook's original single-barrier run (90 %: Heston 13.4297, BS 13.5781 with the
unmatched volatility, a 1.1 % gap) is consistent, within Monte Carlo noise, with the 90 % row above (0.65 %) once the
volatility mismatch of 9.6 is accounted for.

### 9.8 A pitfall: discrete monitoring

A simulation checks the barrier only on its dates. A path can dip below the barrier *between* two dates and be missed,
so the discount is underestimated, all the more as the barrier is near the spot. For BS this can be checked
against the exact continuous-monitoring formula, and it can be predicted (Broadie, Glasserman and Kou, 1997): a
discretely monitored down barrier is priced like a continuously monitored one *shifted away from the spot* by the
factor $e^{-0.5826\,\sigma\sqrt{\Delta t}}$. Discount at 97 % against the number of dates (300 000 paths;
[`experiments/02`](experiments/02_barrier_vs_black_scholes.py), part B; the plain price is 13.4735):

| Monitoring dates | BS Monte Carlo | BS exact + shift (prediction) | Heston-QE | Heston cheaper by |
|---|---|---|---|---|
| 100 | 0.7437 | 0.7392 | 1.7861 | 8.19 % |
| 400 | 0.8422 | 0.8481 | 2.0526 | 9.58 % |
| 800 | 0.8760 | 0.8825 | 2.1590 | 10.19 % |
| 1600 | 0.9002 | 0.9075 | 2.1822 | 10.20 % |
| continuous (exact BS) | | **0.9704** | | |

The shift predicts the BS simulation within about 1 % at 97 % and 99 % (a few percent at 95 %, where the discount is tiny). Both models are underestimated with few dates, and Heston is
not fully converged even at 1600. What is stable is the **gap between the models** (8.2 % to 10.2 % at 97 %, 4.7 % to 5.7 %
at 95 %). For a barrier at 99 %, the same gap goes 1.75 %, 3.74 %, 4.74 %, 5.31 % for 100, 400, 800, 1600 dates: not
stabilized, so *the 99 % figure (and anything closer) is not a reliable measurement*. Hence 800 dates for the barrier
results, whereas 100 suffice for the plain call.

### 9.9 The hedge ratio (Delta)

**Purpose.** A bank that sells the barrier option loses money when the underlying rises (the option is worth more) and
hedges by holding some units of the underlying. The right number is the **Delta**, $\Delta=\partial P/\partial S_0$: if
the SPY rises by 1, the option rises by about $\Delta$. It is computed to show that the model changes the *hedge*
as well as the price.

**Which option.** The same 90 % down-and-out call as before: strike 765.61 and barrier 689.05 fixed in dollars (they
are contract terms and do not move when we imagine the spot moving), 32 days.

**In practice.** The price is a curve of the starting spot. Under Monte Carlo it is known only at chosen points, so the
slope is measured by a **central finite difference**:

$$\Delta\approx\frac{P(S_0+\varepsilon)-P(S_0-\varepsilon)}{2\varepsilon},\qquad \varepsilon=1\,\%\text{ of the spot}\ (7.656).$$

Both prices use the *same random numbers* (same seed), so the two runs are the same scenarios with a shifted starting
point and the Monte Carlo noise largely cancels in the difference (an estimate puts the noise on $\Delta$ at about 0.003 even
without this trick at $\pm1$ %, but it is essential for smaller bumps). Price of the barrier option against the
starting spot (strike and barrier fixed; [`experiments/03`](experiments/03_delta.py)):

| Starting spot | 750.30 (-2 %) | 757.95 (-1 %) | 765.61 | 773.27 (+1 %) | 780.92 (+2 %) |
|---|---|---|---|---|---|
| Heston | 5.2485 | 8.8177 | 13.4629 | 18.8909 | 24.8614 |
| Black-Scholes (matched vol) | 6.8180 | 9.7929 | 13.5062 | 17.9612 | 23.1177 |

<p align="center">
  <img src="figures/delta_price_vs_spot.png" width="540" alt="Barrier option price against starting spot">
</p>
<p align="center"><em>Figure 9. The two curves cross near today's spot (same price) with different slopes: the Delta.</em></p>

* $\pm1$ %: Heston $(18.8909-8.8177)/15.312=$ **0.658**, BS $(17.9612-9.7929)/15.312=$ **0.533** (the notebook found 0.6571
  and 0.5333).
* With $\pm2$ %, Heston gives 0.640 and BS 0.532: the price curve is convex, and a wider chord averages slopes. $\varepsilon$ is a
  compromise between noise (too small) and curvature (too large).
* **Method check on a plain call**, where the exact Delta is known: BS 0.5334 against 0.5339, Heston 0.6573 against
  0.6623 ($=e^{-qT}P_1$). The method is accurate to about 0.005.

**The Delta gap does not come from the barrier.** For a *plain* call with the same price (13.4735), the Delta is already
**0.6623 under Heston and 0.5339 under BS**. At a 90 % barrier the barrier changes the Delta hardly at all (0.658 and 0.534).
So the cell shows "the model changes the hedge ratio", not "the barrier changes the hedge ratio".

**No model's Delta can be declared right.** A Delta depends on an assumption about what the volatility *of this option*
does when the spot moves (the strike is fixed, so the option's moneyness changes). One plain at-the-money call, four
answers ([`experiments/03`](experiments/03_delta.py), part C):

| Assumption on the volatility when the spot moves | Delta |
|---|---|
| (1) BS: the volatility stays at 13.76 % | **0.534** |
| (2) The market smile (the fitted SVI) moves with the spot: the volatility of this strike goes from 13.10 % (spot -1 %) to 14.39 % (+1 %) | **0.607** |
| (3) Heston with the *initial variance held fixed* when the spot is bumped: volatility 12.73 % to 14.88 % | **0.662** |
| (4) Heston *minimum-variance* Delta: the variance tends to fall when the spot rises ($\rho<0$) | **0.423** |

When the spot rises the strike becomes relatively lower, which moves it to the left of the smile where volatilities are
higher; hence (2) and (3) exceed (1). Decomposition: $\Delta\approx\Delta_{BS}+\mathrm{Vega}\times\frac{\partial\sigma_{\text{imp}}}{\partial S}=0.5339+0.1264=0.6604$,
against 0.6623 exactly for (3). For (4), $\Delta_{MV}=\frac{\partial C}{\partial S}+\frac{\rho\sigma_v}{S}\frac{\partial C}{\partial v_0}$
$=0.6623+(-0.00204)(117.5)=0.423$. Choosing between these requires data on how the smile really moves with the underlying,
which a single-day snapshot does not provide; a hedging backtest on history would. The Delta computed in the notebook
is (3), a convention among others.

### 9.10 Parameter uncertainty is a risk of its own

Section 8.6 showed that very different $(\kappa,\theta,v_0,\sigma_v)$ fit the smile almost equally well. Do they price the
barrier the same? For the five interior values of $\kappa$ of the profile (smoothed smile; 300 000 paths, 400 dates;
[`experiments/04`](experiments/04_kappa_profile_and_model_risk.py)):

| $\kappa$ imposed | Fit RMSE | ATM vol | Plain call | Plain-call Delta | Discount 97 % | 95 % | 92 % | 90 % |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.733 | 13.92 % | 13.610 | 0.666 | 2.194 | 0.832 | 0.210 | 0.085 |
| 5 | 0.719 | 13.91 % | 13.600 | 0.665 | 2.145 | 0.801 | 0.200 | 0.079 |
| 10 | 0.698 | 13.89 % | 13.587 | 0.663 | 2.121 | 0.791 | 0.197 | 0.076 |
| 20 | 0.661 | 13.87 % | 13.568 | 0.661 | 2.023 | 0.718 | 0.169 | 0.062 |
| 40 | 0.619 | 13.85 % | 13.554 | 0.657 | 1.868 | 0.647 | 0.142 | 0.052 |

The five sets have the same at-the-money volatility, almost the same plain price and the same plain-call Delta, yet
the barrier discount **falls by 15 % (barrier at 97 %), 22 % (95 %), 32 % (92 %) and 39 % (90 %)** between $\kappa=2$ and
$\kappa=40$ (Figure 5, right). Parameter uncertainty is therefore not negligible. It remains **smaller than the effect of
choosing Heston over BS**: even the lowest set gives a discount of 1.87 at 97 % against 0.89 (simulated) to 0.97 (exact) for BS, and 0.65 at 95 %
against 0.05 to 0.06 (the Heston values use 400 dates and would be higher with finer monitoring). A caveat: these parameter sets were calibrated on the smoothed smile (rebuilt from the SVI), not on
the raw quotes, and the set at $\kappa=40$ has $\sigma_v=2.98$, close to its bound.

---

## 10. Conclusions

The project follows one argument from data to decision, and each link rests on a measurement.

1. **The flat-volatility hypothesis is false on real data.** The implied volatility of SPY calls runs from about 11.5 % to
   25.7 % across moneyness, and the bid-ask intervals of the two ends of the smile are 5 vol points apart. No single
   $\sigma$ is compatible with the quotes (section 6).
2. **A smooth curve describes one smile; a model must do more.** SVI fits maturity 1 with an RMSE of 0.50 vol point.
   Heston, with five parameters that must also provide dynamics, reaches 0.66 (a lower median error, a higher worst
   error). The comparison has no single winner, and SVI cannot price path-dependent products (sections 7 and 8.5).
3. **Heston passes the multi-maturity test but its parameters cannot be interpreted one by one.** One parameter set fits two
   maturities at no cost on the first. But $\kappa$ sits on its bound, $\sigma_v\approx2.4$ and the Feller condition is
   violated. What the calibration really determines is the expected average variance over the option's life, the
   at-the-money volatility and $\rho\approx-0.64$ (sections 8.5 to 8.7).
4. **The simulation scheme is not a detail.** Under these parameters a naive Euler scheme stays about 4 % off on a plain
   call with 5000 steps, whereas QE is correct from 20 steps; barriers additionally need fine monitoring (sections 9.3,
   9.4, 9.8).
5. **The model changes the price of a path-dependent product, by an amount that depends on the barrier's distance.** With
   Black-Scholes matched to the Heston plain-call price, the Heston barrier call is 0.07 % cheaper at 85 % of spot, 0.65 % at
   90 %, 5.5 % at 95 % and about 10 % at 97 to 98 %, and the gap must close again when the barrier approaches the
   spot. The effect is negligible beyond about 2.5 standard deviations of the move and largest within about 1.3 (section 9.7).
6. **The model also changes the hedge, independently of the barrier.** At the same plain-call price the Delta is
   0.66 under Heston and 0.53 under Black-Scholes, and one option has Deltas between 0.42 and 0.66 depending on how the
   volatility is assumed to move with the spot. Without data on that movement none is "the" Delta (section 9.9).
7. **Calibration uncertainty is a model risk.** Equally good fits give barrier discounts that differ by 15 to 39 %,
   although less than the Heston-versus-BS effect (section 9.10).

**What a practitioner can take from it.** Agreement on vanilla prices does not make two models interchangeable for
exotic products: the product's sensitivity to the *distribution of the path* decides how much the model matters, and
the answer must be quantified product by product. A calibration should be accompanied by its identification
diagnostics (parameters on bounds, profile of the objective), because a good fit can hide parameters that are not
determined, and these then propagate into the price of exotic products.

---

## 11. Limitations and next steps

I would rather state the limits than let the numbers suggest more than they prove.

| # | Limitation | Why it matters | What I would do |
|---|---|---|---|
| 1 | **No market price for the barrier option.** | The project measures the *difference* between models; it cannot say which is right. | Backtest the hedges of each model on historical data; compare with other smile-consistent models (local volatility, stochastic-local volatility, jumps, rough volatility), which would also show the dispersion across models. |
| 2 | One snapshot (one day, one underlying, two maturities). | Findings may be specific to that day. | Repeat over several days and maturities; calibrate the whole surface. |
| 3 | $\kappa$ on its bound, $\sigma_v\approx2.4$, Feller violated. | Parameters are not individually reliable. | Add a long maturity (about 6 months) and see whether $\kappa$ leaves the bound; regularize or fix $\kappa$ to a prior and report the sensitivity. |
| 4 | Different moneyness windows: 0.90 to 1.10 for maturity 1, 0.95 to 1.10 for maturity 2. | The two maturities do not cover the same region, which may help the near-perfect SVI fit on maturity 2 and the joint calibration. | Print `calls2["moneyness"].min()`, rerun with `m_min=0.90`, compare. |
| 5 | SVI's $a$ is on its lower bound on real data. | Other parameters may compensate (shown on synthetic data only). | Relax the bound to $-0.01$ in `calibrate_svi`, check $w_{\min}\ge0$, and compare $a$, $\rho$ and the RMSE. |
| 6 | Errors were not compared with bid-ask intervals zone by zone on the real data. | Intervals are 100 times wider on the left wing than on the right. | Report, per moneyness zone, the median error of each model and the share of options whose model price lies inside the quoted spread; locate the worst errors. |
| 7 | Discrete monitoring (800 dates); results at 99 % and beyond are unreliable; Heston is not fully converged. | The Heston discount is slightly underestimated. | Brownian-bridge crossing probabilities between dates, or the Broadie-Glasserman-Kou shift adapted to stochastic volatility. |
| 8 | QE without martingale correction and with a fixed $\psi_c=1.5$. | Small residual bias is possible. | Implement QE-M and vary $\psi_c$. |
| 9 | The Delta of the notebook holds $v_0$ fixed; no hedging performance is measured. | One convention among several. | Measure the P&L of discrete delta-hedging for each convention on simulated and on historical paths. |
| 10 | At the money, barrier below the strike, two maturities only for Heston. | Other strikes and barrier types (up-and-out, knock-in) may behave differently. | Repeat with other strikes (matched volatility depends on the strike) and on other barrier types. |
| 11 | Experiments 04 and 06 use a smoothed copy of the smile rebuilt from the fitted SVI. | It has no quote noise and no jumps. | Rerun on the frozen real chain (`data/`). |
| 12 | American options treated as European; continuous dividend yield; a single risk-free rate. | Justified here (calls, no ex-dividend date before maturity), but a convention. | Use a dividend-aware model or a forward curve from put-call parity. |
| 13 | The notebook was run interactively: some cells were executed out of order and the data are live. | Some cells may have used different snapshots. | Freeze the data, run `Restart` then `Run All`, and use the consistency check of `docs/notebook_patch_cells.py`. |

---

## 12. Pitfalls met along the way

| Pitfall | Symptom | Fix |
|---|---|---|
| Last trade price instead of mid | `NaN` implied vols on some deep in-the-money strikes | mid of bid and ask |
| `^IRX` quoted in percent | absurd prices | divide by 100 |
| Moneyness window too wide | wing volatilities around 45 %, numerical artefacts | window 0.90 to 1.10 (the Vega is tiny in the wings) |
| Yahoo `dividendYield` with inconsistent units | wrong $q$ | rebuild $q$ from the 12-month dividend history |
| SVI optimizer too early | stops after a few iterations with parameters near their start | loss $\times10^6$ and tight tolerances (experiment 10) |
| Complex logarithm in the original Heston formula | branch jumps, wrong prices for some parameters | formulation of Albrecher et al. (2007) |
| Euler scheme with Feller violated | price 4 % too high with 5000 steps | QE scheme (experiment 01) |
| Black-Scholes volatility not matched to the Heston plain price | an artificial gap between models | match the volatility on the plain call (section 9.6) |
| Barrier monitored on too few dates | discount underestimated, gap not stabilized | at least 800 dates; compare with the exact BS formula and its shift |
| Reading one criterion (RMSE or median) | contradictory rankings | several criteria plus the bid-ask intervals |
| Quoting a Delta without its convention | Deltas from 0.42 to 0.66 for one option | state the assumption on the volatility |
| Live data and out-of-order cells | variables from different snapshots | frozen snapshot, reload with `float_precision="round_trip"` (the default CSV reader perturbs floats by about $10^{-15}$, enough to change the last digits of an SVI fit), consistency check |

---

## 13. Repository structure and reproduction

```
spy-vol-surface-heston/
├── README.md
├── LICENSE                           MIT
├── requirements.txt
├── pytest.ini
├── notebook.ipynb                    original analysis on real SPY data (snapshot 2026-09-28), comments in French
├── src/
│   ├── black_scholes.py              BS price, Vega, implied volatility (Brent), closed-form down-and-out call
│   ├── svi.py                        raw SVI and its calibration
│   ├── heston.py                     characteristic function, reference and fast pricers, Delta, calibration
│   └── monte_carlo.py                QE and Euler schemes for Heston, exact GBM
├── tests/                            30 automated tests (pricing, no-arbitrage, calibration recovery, simulators)
├── experiments/                      reproducible analyses that go beyond the notebook (00 to 12) and run_all.sh
├── results/                          console output of every experiment (the numbers quoted in this README)
├── figures/                          figures of the experiments; figures/notebook/ = exports of the notebook
├── config/reference_params.json      parameters printed by the notebook (snapshot 2026-09-28)
├── docs/notebook_patch_cells.py      improved cells for the notebook (checks, snapshot, matched-vol barrier, Delta)
└── data/                             frozen data (see data/README.md)
```

**Installation.** Python 3.10 or later (developed with 3.12).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Tests.** `pytest` (about 45 s). They check, among other things: the implied-volatility round trip, the
closed-form barrier against a Brownian-bridge Monte Carlo, the Heston martingale property and BS limit, the
parameter-recovery of both calibrations, and that QE is unbiased where Euler is not.

**Experiments.** `bash experiments/run_all.sh` writes the console output of every script to `results/` and the figures
to `figures/` (about 15 to 20 minutes on one core). No market data is needed: they use `config/reference_params.json`.

| Script | What it reproduces | Section |
|---|---|---|
| `00_bid_ask_intervals.py` | non-overlapping bid-ask volatility intervals of strikes 690 and 840 | 6.1 |
| `01_euler_vs_qe.py` | bias of Euler and QE against the exact price | 9.3 |
| `02_barrier_vs_black_scholes.py` | matched-vol barrier comparison by level; discrete-monitoring convergence | 9.6 to 9.8 |
| `03_delta.py` | finite-difference Delta, method check, four Deltas | 9.9 |
| `04_kappa_profile_and_model_risk.py` | profile in $\kappa$; barrier discount for several $\kappa$ (`--stage profile` then `--stage barrier`) | 8.6, 9.10 |
| `05_identifiability_synthetic.py` | recovery of $\kappa$ with 1, 2, 4 maturities on a synthetic Heston market | 8.6 |
| `06_optimizer_comparison.py` | TRF against L-BFGS-B for Heston and SVI | 8.4 |
| `07_bs_limit_check.py` | QE barrier machinery reduces to BS when $\sigma_v\to0$ | 9.5 |
| `08_heston_parameter_effects.py` | effect of $\rho$ and $\sigma_v$ on the smile | 8.1 |
| `09_heston_bs_limit_price.py` | Heston price converges to BS as $\sigma_v\to0$ | 8.3 |
| `10_svi_optimizer_pitfalls.py` | SVI optimizer scaling; bound on $a$ (synthetic) | 7.3, 7.5 |
| `11_dividend_sensitivity.py` | shift of implied vols caused by the dividend-yield convention | 4 |
| `12_fitted_parameters_diagnostics.py` | geometry of the fitted SVI; Heston diagnostics | 7.4, 8.5 |

The outputs stored in `results/` were produced with Python 3.12, NumPy 2.4.4 and SciPy 1.17.1, with fixed random seeds
(re-running experiments 00 to 08 reproduced them exactly; 09 to 12 are deterministic or seeded). On other library versions the Monte Carlo figures can differ in the
last digits.

**The notebook** needs an internet connection (Yahoo Finance) and is run from the repository root so that
`from src...` works. Its cells, by purpose:

| Notebook cells | Content | Section |
|---|---|---|
| 0 to 5 | download, maturity choice, filters, spot, $r$, $q$ | 4 |
| 6 to 8 | implied volatilities and the smile | 5, 6 |
| 9 to 12 | SVI calibration and figures | 7 |
| 13 to 19 | Heston: checks, parameter recovery, calibration, comparison with SVI | 8.3 to 8.5 |
| 20 to 26 | second maturity, joint calibration, per-maturity comparison | 8.7 |
| 27 to 29 | Monte Carlo validation, single-barrier price, Delta | 9.5, 9.7, 9.9 |

The data are live, so a re-run gives different numbers. For an exactly reproducible run, freeze the data with the patch
cells in `docs/notebook_patch_cells.py` (the notebook figures keep their French axis labels).

*This is a research and learning project. Nothing in it is investment advice.*

---

## 14. References

* Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007). The little Heston trap. *Wilmott Magazine*, January, 83-92.
* Andersen, L. (2008). Efficient simulation of the Heston stochastic volatility model. *Journal of Computational Finance*, 11(3), 1-42.
* Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3), 637-654.
* Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall.
* Broadie, M., Glasserman, P. and Kou, S. (1997). A continuity correction for discrete barrier options. *Mathematical Finance*, 7(4), 325-349.
* Byrd, R. H., Lu, P., Nocedal, J. and Zhu, C. (1995). A limited memory algorithm for bound constrained optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190-1208.
* Coleman, T. F. and Li, Y. (1996). An interior trust region approach for nonlinear minimization subject to bounds. *SIAM Journal on Optimization*, 6(2), 418-445.
* Feller, W. (1951). Two singular diffusion problems. *Annals of Mathematics*, 54(1), 173-182.
* Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. Presentation, Global Derivatives & Risk Management, Madrid.
* Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley.
* Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59-71.
* Gil-Pelaez, J. (1951). Note on the inversion theorem. *Biometrika*, 38(3-4), 481-482.
* Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *Review of Financial Studies*, 6(2), 327-343.
* Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1), 141-183.
* Reiner, E. and Rubinstein, M. (1991). Breaking down the barriers. *Risk*, 4(8), 28-35.
