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
# follow-ups (each ~5-15 min, can run in parallel)
for fs in own_us_x own_us_intl_x own_us_intl_ext; do python -m bhsl.run_experiment --feature-set $fs; done
python -m bhsl.run_experiment --feature-set own_us_intl --per-regime
python -m bhsl.compare             # -> results/comparison/*.csv, results/figures/*.png
python -m bhsl.backtest            # stretch goal: trading backtest -> results/backtest/
# metric CSVs can be rebuilt from saved predictions without retraining:
#   python -m bhsl.run_experiment --feature-set own_us_intl --metrics-only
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
  compare.py             CLI: feature-set lift, regime differences, accuracy vs majority,
                         calibration, all with date-bootstrap CIs; results figures
  figures.py, plotting.py  data/method figures; shared slide style
  backtest.py            CLI: stretch goal, would the predictions have made money
tests/                   synthetic-data tests for look-ahead, labels, splits
results/<feature_set>/   metrics CSVs [tracked]; predictions.parquet               [ignored]
results/comparison/      lift, regime-difference, vs-majority, calibration tables  [tracked]
results/backtest/        backtest summary and per-period returns                   [tracked]
results/figures/         slide figures                                             [tracked]
```

## Design

**Data.** Index closes come from the Kaggle file. Stock prices (split and dividend adjusted) come from Yahoo Finance via `yfinance`. All series are aligned to the US trading calendar (NYA's dates). Foreign indexes are forward-filled across their own holidays for at most 3 days. Rows with longer gaps are dropped. Index volume is not used because ~38% of it is recorded as 0. Three intended tickers (K, BK, MMC) no longer return price history from Yahoo, so MCK, BEN and ADM replaced them.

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
| `own_us_x` | `own_us` + 60-day stock beta + beta × each US index return | follow-up: interactions |
| `own_us_intl_x` | `own_us_x` + international + beta × each international return | follow-up: interactions (compare with `own_us_x`) |
| `own_us_intl_ext` | `own_us_intl` + Shanghai, Shenzhen, Taiwan (10 foreign markets) | follow-up: robustness |
| `own_us_intl --per-regime` | `own_us_intl`, one model per volatility tercile | follow-up: regime-specific models |

*Why interactions.* An index return is the same number for every stock on a given day, so on its own it can only move every stock's prediction together. Beta × index return lets a foreign sell-off push high-beta stocks down more than low-beta ones, which is the only way index information could improve same-day ranking. India (from 2007) and South Africa (from 2012) start too late to use; the Chinese indexes are forward-filled up to 10 days because those markets close for a week at Lunar New Year and in October.

**Validation.** Expanding-window walk-forward by year. For test year *Y* (2006 … 2021), the model trains on every row whose label is fully resolved before Jan 1 of *Y*. Training rows whose 5-day forward window reaches into *Y* are purged. Random splits are never used.

**Regimes.** For each fold, the volatility terciles (low/medium/high) use cutoffs computed from the *training* dates' NYA 20-day volatility. Bull means NYA is above its 200-day MA and bear means it is below. Every metric is reported per regime.

*Why regimes might matter.* There's no reason to expect one fixed relationship between foreign markets and US relative returns. Correlations between international equity markets rise in volatile bear markets (Ang & Bekaert, 2002), and volatility spills across New York, London and Tokyo (Hamao, Masulis & Ng, 1990). In calm markets, foreign moves may be mostly local noise. In stressed markets, they may carry shared global information that hits some US stocks harder than others, for example high-beta or internationally exposed firms. A model fitted to all periods could average these relationships away, so we measure the gain from international features separately in each regime instead of assuming it's constant.

**Comparing feature sets** (`bhsl/compare.py`). Every feature set is evaluated on identical rows and splits, so we compare the predictions row by row (paired). The 95% confidence intervals come from a bootstrap that resamples whole *dates*, not rows: all stocks on the same day move together, and resampling rows would make the intervals far too narrow. Two AUCs are reported:
- **Pooled AUC:** one AUC over all test rows. It rewards ranking stocks against each other *and* predicting what share of stocks beats NYA in a given week.
- **Cross-sectional AUC:** AUC within each date, averaged over dates. It rewards only ranking stocks against each other on the same day. Index features take the same value for every stock on a date, so they can raise this number only through interactions with stock-level features. Logistic regression has no interaction terms, so for it, any gain from index features shows up in pooled AUC only.

**Is a gain bigger in one regime?** Two overlapping confidence intervals don't settle that, so we test it directly: the gain in high volatility minus the gain in low volatility (and bear minus bull), with both gains recomputed on the same date resample.

**Multiple comparisons.** Each table reports a raw bootstrap p-value and a Benjamini–Hochberg q-value (false discovery rate) over every overall and regime test in that table: 96 tests in the lift table (8 comparisons × 2 models × 6 slices), 32 in the regime-difference table, 108 in the vs-majority table.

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

### Is the gain bigger in stressed markets? (gain in regime A − gain in regime B)

| Added group | Model | High − low vol | Bear − bull |
|---|---|---|---|
| US market | logreg | **+0.017** [+0.002, +0.034], p = 0.02, q = 0.30 | **+0.017** [+0.000, +0.033], p = 0.04, q = 0.34 |
| US market | AdaBoost | +0.008 [−0.004, +0.019] | +0.002 [−0.010, +0.013] |
| International | logreg | +0.001 [−0.012, +0.013] | −0.002 [−0.015, +0.011] |
| International | AdaBoost | +0.006 [−0.007, +0.020], p = 0.37 | +0.009 [−0.004, +0.023], p = 0.14 |

### Follow-up experiments: Δ AUC overall [95% CI]

| Comparison | Logistic regression | AdaBoost |
|---|---|---|
| International, with beta interactions (`own_us_intl_x` vs `own_us_x`) | −0.004 [−0.012, +0.005] | +0.001 [−0.006, +0.008] |
| … same, cross-sectional AUC | −0.000 [−0.008, +0.008] | +0.001 [−0.003, +0.006] |
| Beta interactions (`own_us_intl_x` vs `own_us_intl`) | −0.003 [−0.009, +0.003] | −0.003 [−0.008, +0.002] |
| 10 international markets (`own_us_intl_ext` vs `own_us`) | −0.004 [−0.010, +0.003] | −0.006 [−0.012, +0.000] |
| One model per volatility tercile (vs one pooled model) | +0.000 [−0.006, +0.007] | −0.006 [−0.014, +0.001] |

### Accuracy and calibration

No model beats always predicting the training majority class ("outperform") on accuracy. With `own_us_intl`, logreg is 51.7% vs 51.8% for the majority guess (−0.1 pp [−1.0, +0.8]); AdaBoost is −0.0 pp [−0.9, +0.8]. In high-volatility and bear periods both models beat it by 1.2–1.7 pp, but those CIs include zero. Accuracy at a 0.5 threshold is the wrong yardstick for a signal this weak: the models rank better than chance (AUC) but rarely move a probability across 0.5 in the right direction. That's why the comparisons use AUC.

| Feature set | Logreg acc / precision / recall / F1 | AdaBoost acc / precision / recall / F1 |
|---|---|---|
| majority | 0.518 / 0.518 / 1.000 / 0.682 | same |
| `own` | 0.515 / 0.522 / 0.746 / 0.614 | 0.518 / 0.523 / 0.787 / 0.628 |
| `own_us` | 0.519 / 0.526 / 0.712 / 0.605 | 0.518 / 0.524 / 0.735 / 0.612 |
| `own_us_intl` | 0.517 / 0.526 / 0.681 / 0.593 | 0.517 / 0.526 / 0.675 / 0.591 |
| `all` | 0.516 / 0.526 / 0.640 / 0.578 | 0.512 / 0.523 / 0.657 / 0.583 |

All at a 0.5 threshold, with "outperform" as the positive class. The majority baseline has the highest F1 only because it predicts "outperform" for every row (recall 1.0). Adding features makes the models more selective: precision rises slightly and recall falls.

Logistic regression is well calibrated (expected calibration error 0.012: when it says 53%, about 53% outperform). AdaBoost is overconfident (ECE 0.038): its probabilities run from about 40% to 63%, but the observed rate only spans 49–55%. That's why AdaBoost's Brier score is worse than the majority baseline's even though its AUC is higher.

### Findings

1. **Q1: international markets add nothing measurable once the US market is included.** The gain is within ±0.002 AUC for both models, and every confidence interval contains zero.
2. **Q2: market context helps more in stressed markets, but the evidence is moderate.** Adding US *and* international features to the baseline raises AUC by about +0.015 in high-volatility periods (logreg +0.017 [+0.003, +0.030]; AdaBoost +0.015 [+0.002, +0.027]) and in bear markets, and roughly nothing in calm markets. Tested directly, the US-market gain for logreg is bigger in high than in low volatility by +0.017 [+0.002, +0.034] (p = 0.02). The international-only gain shows no regime difference (AdaBoost leans positive in bear markets, p = 0.14). **After the false-discovery-rate correction, none of these regime effects is significant (smallest q ≈ 0.19)**, so treat them as suggestive, not established. The Q1 null doesn't depend on the correction: the international gain is near zero even uncorrected.
3. **The gain comes from timing, not stock picking.** Overall cross-sectional AUC (ranking stocks on the same day) moves by at most 0.0012 for any feature group, and no regime slice shows a significant cross-sectional gain. Market features help predict *how many* stocks beat NYA in a given week, mostly by picking up when large caps lead or lag the broad index. They don't help pick *which* stocks will win.
4. **Feature importance overstates international features.** AdaBoost gives them about 40% of its importance (Hang Seng and Nikkei 5-day returns rank in the top 7), yet they don't improve test AUC. The trees split on them, but those splits don't carry over to new years. Part of that share also comes from numbers: the international group has 14 features to the own-stock group's 8. Importance measures usage, not value.
5. **Regime information doesn't help as model input.** Adding regime features slightly *hurts* AdaBoost (−0.004 [−0.007, −0.000]). Training a separate model per volatility tercile doesn't help either: each model sees a third of the data, and the loss outweighs any gain from specializing.
6. **The null result holds up under every follow-up.** Beta interactions give international features a way to change *which* stocks win; they don't, in pooled or cross-sectional AUC. Adding three more Asian markets doesn't help either (slightly worse, if anything, from the extra noise features).
7. Every model sits close to chance (AUC 0.51–0.52) and doesn't beat the majority class on accuracy. Its value is as a controlled comparison, not a trading signal.

Caveats: AdaBoost runs vary by about ±0.0006 AUC. Dates are resampled as whole units, but neighboring weeks are still correlated, so the confidence intervals may be slightly narrow. The BH correction treats every slice as a separate hypothesis, which is conservative for the pre-planned Q1/Q2 tests.

### Stretch goal: would it have made money? (`bhsl/backtest.py`)

Uses the saved predictions, no retraining. Every sample date (weekly) we rebalance and hold for the next 5 trading days, so holding periods are back to back. Costs are 10 bps per side, charged on the share of holdings that changes (about 55–60% of each leg turns over every week).

| Strategy (`own_us_intl`) | What it tests | Logreg: return/yr before → after costs | AdaBoost: before → after | Sharpe after costs (logreg / AdaBoost) |
|---|---|---|---|---|
| Long top 20%, short bottom 20% | Stock picking | +13.6% → +1.9% | +11.6% → +0.8% | 0.10 / 0.05 |
| Top 20% minus all 113 stocks | Long-only stock picking | +7.2% → +1.2% | +6.0% → +0.3% | 0.11 / 0.03 |
| Long stocks vs NYA when the model expects them to win, else reverse | Timing (where market features helped) | +0.7% → −8.9% | +3.3% → −5.2% | −2.04 / −1.19 |
| Always long our stocks vs NYA (no model) | Survivorship bias | +8.1% | +8.1% | 2.02 |

1. **Stock picking makes money before costs and almost none after.** The long-short spread is real (+13.6%/yr, t ≈ 3.0), but it trades about 60% of each leg every week, and it breaks even at about 11–12 bps per side (11–14 across feature sets). That's roughly what a small investor pays, and more than a large one does.
2. **It isn't the international features.** Own-stock features alone do as well as or better than the full feature set, which fits the main finding. Logistic regression's weights point to short-term reversal (recent losers bounce back), a well-known effect that is strongest in crises. Almost all the profit comes from high-volatility weeks (about +38%/yr before costs, vs about 0 in low volatility), mostly 2008–09.
3. **Timing loses money.** It earns less than just staying long even before costs, and switching sides costs 40 bps a time. The pooled-AUC gain from market features is too small to trade.
4. **Survivorship bias is large.** Holding our 113 stocks against NYA earns 8.1%/yr with a Sharpe ratio of 2.0 and no model at all, because the stocks were picked in 2021 from the S&P 500. That's why the stock-picking strategies are measured within our universe, where this bias cancels out.

Figures: `backtest_10k.png` and `backtest_10k.gif` (slide version: what $10,000 in the long-short strategy becomes, before and after costs; the GIF draws the lines in over time), `backtest_sharpe.png` (all strategies, all feature sets), `backtest_long_short.png` (cumulative, before and after costs), `backtest_timing.png` (timing vs always long).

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
| `regime_difference.png` | Q2 tested directly: gain in high − low vol and bear − bull |
| `followups_lift.png` | Interactions, 10 markets, per-regime models: pooled and same-day AUC |
| `intl_x_lift_cs_auc_by_regime.png` | International-with-interactions gain in same-day AUC, per regime |
| `accuracy_vs_majority.png` | Accuracy minus the majority-class guess, per regime |
| `calibration.png` | Predicted vs observed outperformance rate |

Regenerate with `python -m bhsl.figures` (data and method figures) and `python -m bhsl.compare` (results figures).

## Known limitations

- **Survivorship bias:** the universe is stocks that were still in the S&P 500 and listed in 2021, chosen in hindsight. This affects all feature sets equally, so the *relative* comparison holds up better than the absolute numbers.
- **Mostly large caps:** these stocks make up most of the NYSE Composite's weight, which limits how far they can deviate from the benchmark. That may be part of why the effects are small.
- **Benchmark excludes dividends:** stock prices are dividend-adjusted (total return), but the Kaggle NYA series is a price index (its "Adj Close" equals its Close). Stocks get their dividends (~2%/yr) and the benchmark doesn't, which tilts the labels toward "outperform" (part of the 51.6% base rate) and inflates the always-long backtest return. It shifts all feature sets equally, so the comparisons are unaffected; a total-return benchmark would fix it.
- Yahoo's adjusted prices can be revised over time, so re-downloading may shift results slightly.
- Kaggle index data ends in late May / early June 2021, and 2021 is a partial test year.

## Next steps

- [x] Run all four feature sets and tabulate the gains, overall and per regime
- [x] Date-bootstrap significance for each gain
- [x] Feature importance over time, including 2008 and 2020
- [x] Direct test of regime differences; false-discovery-rate correction
- [x] Accuracy vs majority baseline; calibration
- [x] Interaction features (stock beta × index return)
- [x] Regime-specific models vs one pooled model
- [x] Extra Kaggle indexes (Shanghai, Shenzhen, Taiwan) as a robustness check; India and South Africa start too late
- [ ] EDA notebook built on the figures above
- [x] Stretch goal: long-short / long-only / timing backtest with trading costs
- [ ] Other stretch goals: lead-lag between markets, learned regimes (e.g. HMM), regression on `excess_return`
- [ ] Survivorship-free universe (historical index membership) and a total-return benchmark

## References

- Ang, A., & Bekaert, G. (2002). International asset allocation with regime shifts. *Review of Financial Studies*, 15(4), 1137–1187.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Hamao, Y., Masulis, R. W., & Ng, V. (1990). Correlations in price changes and volatility across international stock markets. *Review of Financial Studies*, 3(2), 281–307.
- Mattiuz, C. (n.d.). Stock Exchange Data [Data set]. Kaggle. https://www.kaggle.com/datasets/mattiuzc/stock-exchange-data
