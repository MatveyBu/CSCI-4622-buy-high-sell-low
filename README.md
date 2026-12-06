# Buy High, Sell Low

**Team:** Matvey Bubalo, Anika Nagpal, Jaron Barrett — CSCI 4622

A supervised classifier that predicts whether a US stock will **outperform the NYSE Composite (NYA) over the next 5 trading days**. We use it to answer two questions:

1. Do recent moves in international equity markets add predictive information beyond a stock's own history and the US market?
2. Does that predictive value change across market regimes (low/medium/high volatility, bull/bear)?

The goal is a controlled measurement of *when* global information helps. We are not claiming a trading edge.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m bhsl.download_stocks     # ~1 min: Yahoo Finance prices -> data/stocks/prices.parquet
python -m bhsl.make_dataset        # features + labels -> data/processed/dataset.parquet
python -m bhsl.run_experiment      # baseline (own-stock features) -> results/own/
python -m bhsl.compare             # needs all four sets run; lift tables + figures
pytest                             # leakage / correctness tests
```

To reproduce the main experiment, run every feature set, then compare:

```bash
for fs in own own_us own_us_intl all; do python -m bhsl.run_experiment --feature-set $fs; done
python -m bhsl.compare             # -> results/comparison/*.csv, results/figures/*.png
```

## Repository layout

```
data/
  indexData.csv          Kaggle "Stock Exchange Data" (14 indexes, 1965–2021)   [tracked]
  indexInfo.csv          index -> exchange/region/currency                         [tracked]
  indexProcessed.csv     Kaggle's processed variant (unused)                       [tracked]
  tickers.txt            stock universe (113 S&P 500 names)                        [tracked]
  stocks/                downloaded stock prices                                   [ignored]
  processed/             modeling table                                            [ignored]
bhsl/
  config.py              paths, index lists, dates, horizon, first test year
  data.py                load Kaggle indexes, US-calendar alignment, yfinance download
  features.py            own-stock / market / regime features, labels, dataset assembly
  splits.py              expanding-window walk-forward splits with label purging
  models.py              majority / logistic regression / AdaBoost
  evaluate.py            accuracy, AUC, Brier, log loss; regime assignment
  download_stocks.py     CLI: fetch and cache stock prices
  make_dataset.py        CLI: build the modeling table
  run_experiment.py      CLI: walk-forward train + evaluate, write results
  compare.py             CLI: feature-set lift with date-bootstrap CIs, figures
notebooks/               exploration and figures
tests/                   synthetic-data tests for look-ahead, labels, splits
results/<feature_set>/   predictions + metrics CSVs                                [ignored]
```

## Design

**Data.** Index closes come from the Kaggle file. Stock prices (split and dividend adjusted) come from Yahoo Finance via `yfinance`. All series are aligned to the US trading calendar (NYA's dates). Foreign indexes are forward-filled across their own holidays for at most 3 days. Rows with longer gaps are dropped. Index volume is not used because ~38% of it is recorded as 0.

**Samples.** One row per (stock, date). We sample every 5th US trading day from 2000-01-01 to 2021-05-28, so the 5-day labels never overlap. Rows missing any feature are dropped, which keeps every feature set evaluated on *identical* rows. Current build: **119,666 rows, 113 stocks, 1,059 dates.**

**Label.** `excess_return = stock 5-day forward return − NYA 5-day forward return`; `label = 1` if `excess_return > 0`. About 51.6% of rows are positive.

**Features (30).** All are known at the US close on day *t*.

| Group | Features |
|---|---|
| Own stock (8) | 1/5/20-day returns; price ÷ 20/50/200-day MA − 1; 20-day realized vol; volume ÷ 20-day avg volume |
| US market (4) | 1- and 5-day returns of NYA and Nasdaq (IXIC) |
| International (14) | 1- and 5-day returns of TSX, DAX, Nikkei, Hang Seng, SMI, Euronext 100, KOSPI |
| Regime (4) | NYA 20-day vol; bull flag (NYA > 200-day MA); mean 20-day vol across the 9 indexes; cross-index dispersion of 1-day returns |

Asian and European markets close before the US session, and the TSX closes at the same time as NYSE. That makes their day-*t* returns legitimately known at the US close on day *t*.

**Feature sets** are nested so each comparison isolates one group:

| Set | Contents | Role |
|---|---|---|
| `own` | own stock | **baseline** |
| `own_us` | + US market | control: what plain market context gives |
| `own_us_intl` | + international | **main experiment** (compare with `own_us`) |
| `all` | + regime features | full model |

**Validation.** Expanding-window walk-forward by year. For test year *Y* (2006 … 2021), the model trains on every row whose label is fully resolved before Jan 1 of *Y*. Training rows whose 5-day forward window reaches into *Y* are purged. Random splits are never used.

**Regimes.** For each fold, the volatility terciles (low/medium/high) use cutoffs computed from the *training* dates' NYA 20-day volatility. Bull means NYA is above its 200-day MA and bear means it is below. Every metric is reported per regime.

*Why regimes might matter.* There's no reason to expect one fixed relationship between foreign markets and US relative returns. Correlations between international equity markets rise in volatile bear markets (Ang & Bekaert, 2002), and volatility spills across New York, London and Tokyo (Hamao, Masulis & Ng, 1990). In calm markets, foreign moves may be mostly local noise. In stressed markets, they may carry shared global information that hits some US stocks harder than others, for example high-beta or internationally exposed firms. A model fitted to all periods could average these relationships away, so we measure the gain from international features separately in each regime instead of assuming it's constant.

**Comparing feature sets** (`bhsl/compare.py`). Every feature set is evaluated on identical rows and splits, so we compare the predictions row by row (paired). The 95% confidence intervals come from a bootstrap that resamples whole *dates*, not rows: all stocks on the same day move together, and resampling rows would make the intervals far too narrow. Two AUCs are reported:
- **Pooled AUC:** one AUC over all test rows. It rewards ranking stocks against each other *and* predicting what share of stocks beats NYA in a given week.
- **Cross-sectional AUC:** AUC within each date, averaged over dates. It rewards only ranking stocks against each other on the same day. Index features take the same value for every stock on a date, so they can raise this number only through interactions with stock-level features. Logistic regression has no interaction terms, so for it, any gain from index features shows up in pooled AUC only.

**Interpretation.** The results measure *predictive* value, not causation. A gain from international features means foreign returns contain information that is useful for forecasting; it doesn't mean foreign markets cause US moves. Both may respond to the same global news, and foreign markets may themselves be reacting to the previous US session. The question is only whether that information adds anything beyond what the stock's own history and the US market already provide.

**Models.** `majority` (predicts the training base rate; the floor to beat), `logreg` (standardized logistic regression), and `adaboost` (100 depth-2 trees, learning rate 0.5).

## Results (test years 2006–2021, 86,106 predictions per model)

### AUC by feature set

| Feature set | Logistic regression | AdaBoost |
|---|---|---|
| majority (floor) | 0.502 | 0.502 |
| `own` (baseline) | 0.509 | 0.512 |
| `own_us` | 0.517 | 0.515 |
| `own_us_intl` | 0.516 | 0.516 |
| `all` | 0.516 | 0.512 |

### What each feature group adds: Δ AUC [95% date-bootstrap CI]

| Added group | Logistic regression | AdaBoost |
|---|---|---|
| US market (`own_us` vs `own`) | **+0.008** [+0.002, +0.014] | +0.004 [−0.001, +0.008] |
| International (`own_us_intl` vs `own_us`) | −0.002 [−0.007, +0.004] | +0.001 [−0.005, +0.006] |
| Regime (`all` vs `own_us_intl`) | +0.000 [−0.002, +0.002] | −0.004 [−0.007, −0.000] |

### International gain by regime (`own_us_intl` vs `own_us`)

| Regime | Logistic regression | AdaBoost |
|---|---|---|
| Low vol | −0.004 [−0.010, +0.003] | −0.000 [−0.008, +0.007] |
| Medium vol | +0.002 [−0.008, +0.011] | −0.001 [−0.010, +0.008] |
| High vol | −0.003 [−0.013, +0.008] | +0.006 [−0.006, +0.017] |
| Bull | −0.001 [−0.007, +0.005] | −0.002 [−0.008, +0.004] |
| Bear | −0.003 [−0.016, +0.008] | +0.007 [−0.005, +0.020] |

### Findings

1. **Q1: international markets add nothing measurable once the US market is included.** The gain is within ±0.002 AUC for both models, and every confidence interval contains zero.
2. **Market context helps only in stressed markets.** Adding US *and* international features to the baseline raises AUC by about +0.015 in high-volatility periods (logreg +0.017 [+0.003, +0.030]; AdaBoost +0.015 [+0.002, +0.027]) and in bear markets. In calm markets it adds roughly nothing. Most of that gain comes from the US indexes (logreg high vol: +0.020 [+0.007, +0.034]); the international-only gain is never significant. AdaBoost's international gain is positive in high-vol and bear periods, which fits Q2's hypothesis, but the evidence is weak (p ≈ 0.13–0.18).
3. **The gain comes from timing, not stock picking.** Overall cross-sectional AUC (ranking stocks on the same day) moves by at most 0.0012 for any feature group, and no regime slice shows a significant cross-sectional gain. Market features help predict *how many* stocks beat NYA in a given week, mostly by picking up when large caps lead or lag the broad index. They don't help pick *which* stocks will win.
4. **Feature importance overstates international features.** AdaBoost gives them about 40% of its importance (Hang Seng and Nikkei 5-day returns rank in the top 7), yet they don't improve test AUC. The trees split on them, but those splits don't carry over to new years. Part of that share also comes from numbers: the international group has 14 features to the own-stock group's 8. Importance measures usage, not value.
5. **Regime features don't help as inputs.** The regimes are useful for slicing the evaluation, but adding them as features slightly *hurts* AdaBoost.
6. Every model sits close to chance (AUC 0.51–0.52). Its value is as a controlled comparison, not a trading signal.

Caveats: there are many slices, so a single p ≈ 0.03 should be read with that in mind (no multiple-testing correction). AdaBoost runs vary by about ±0.0006 AUC. Dates are resampled as whole units, but neighboring weeks are still correlated, so the confidence intervals may be slightly narrow.

### Figures (`results/figures/`, 16:9 for slides)

| Figure | Shows |
|---|---|
| `data_index_coverage.png` | Which indexes have data when; the 9 used |
| `data_base_rate_over_time.png` | Weekly share of stocks beating NYA |
| `method_regimes_timeline.png` | NYA with bear periods and volatility terciles |
| `method_correlation_by_regime.png` | Index correlations in low vs high volatility (0.36 → 0.49) |
| `method_walk_forward.png` | Expanding-window splits |
| `headline_lift.png` | **Main result:** Δ AUC from each feature group |
| `intl_lift_auc_by_regime.png` | International gain per regime (Q2) |
| `global_lift_auc_by_regime.png` | US + international gain per regime |
| `intl_lift_cs_auc_by_regime.png` | Same as above, cross-sectional AUC |
| `us_lift_auc_by_regime.png` | US-market gain per regime |
| `auc_by_year_{logreg,adaboost}.png` | AUC per test year for each feature set |
| `importance_share_{logreg,adaboost}.png` | Feature-group share of importance by year |
| `top_features_{logreg,adaboost}.png` | Top 12 features |

Regenerate with `python -m bhsl.figures` (data and method figures) and `python -m bhsl.compare` (results figures).

## Known limitations

- **Survivorship bias:** the universe is stocks that were still in the S&P 500 and listed in 2021, chosen in hindsight. This affects all feature sets equally, so the *relative* comparison holds up better than the absolute numbers.
- **Mostly large caps:** these stocks make up most of the NYSE Composite's weight, which limits how far they can deviate from the benchmark. That may be part of why the effects are small.
- Yahoo's adjusted prices can be revised over time, so re-downloading may shift results slightly.
- Kaggle index data ends in late May / early June 2021, and 2021 is a partial test year.

## Next steps

- [x] Run all four feature sets and tabulate the gains, overall and per regime
- [x] Date-bootstrap significance for each gain
- [x] Feature importance over time, including 2008 and 2020
- [ ] **Interaction features** (e.g. stock beta × index return, stock vol × global vol), so international features can change *which* stocks win, not just how many
- [ ] Test regime-specific models (train separately per volatility tercile) against a single pooled model
- [ ] Add the other Kaggle indexes (Shanghai, Taiwan, India) as a robustness check
- [ ] EDA notebook built on the figures above
- [ ] Stretch goals: lead-lag between markets, learned regimes (e.g. HMM), a simple long-short backtest, regression on `excess_return`

## References

- Ang, A., & Bekaert, G. (2002). International asset allocation with regime shifts. *Review of Financial Studies*, 15(4), 1137–1187.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Hamao, Y., Masulis, R. W., & Ng, V. (1990). Correlations in price changes and volatility across international stock markets. *Review of Financial Studies*, 3(2), 281–307.
- Mattiuz, C. (n.d.). Stock Exchange Data [Data set]. Kaggle. https://www.kaggle.com/datasets/mattiuzc/stock-exchange-data
