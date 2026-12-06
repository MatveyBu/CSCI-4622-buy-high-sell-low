"""Feature and label construction.

Every feature on date t uses only closes up to and including t. Asian and European
markets close before the US session, and TSX closes with NYSE, so day-t index returns
are all known at the US close on day t. The label uses closes t+1 .. t+HORIZON only.
"""

import numpy as np
import pandas as pd

from bhsl import config
from bhsl.data import align_to_us_calendar

ANNUALIZE = np.sqrt(252)

OWN_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d",
    "ma20_ratio", "ma50_ratio", "ma200_ratio",
    "vol_20d", "volume_ratio_20d",
]
US_MARKET_FEATURES = [f"{idx}_ret_{w}d" for idx in config.US_INDEXES for w in (1, 5)]
INTL_FEATURES = [f"{idx}_ret_{w}d" for idx in config.INTL_INDEXES for w in (1, 5)]
REGIME_FEATURES = ["mkt_vol_20d", "mkt_bull", "global_vol_20d", "global_dispersion_1d"]

# Follow-up experiments.
# Interactions: index returns are the same for every stock on a date, so on their own they
# can only shift how many stocks beat the benchmark, not which ones. beta x index return
# lets a market move push high- and low-beta stocks in different directions.
BETA = "beta_60d"
US_INTERACTIONS = [f"beta_x_{f}" for f in US_MARKET_FEATURES]
INTL_INTERACTIONS = [f"beta_x_{f}" for f in INTL_FEATURES]
EXTRA_INTL_FEATURES = [f"{idx}_ret_{w}d" for idx in config.EXTRA_INTL_INDEXES for w in (1, 5)]

# Nested feature sets for the experiments. "own" is the baseline; comparing
# "own_us" to "own_us_intl" isolates what international markets add beyond the US market.
FEATURE_SETS = {
    "own": OWN_FEATURES,
    "own_us": OWN_FEATURES + US_MARKET_FEATURES,
    "own_us_intl": OWN_FEATURES + US_MARKET_FEATURES + INTL_FEATURES,
    "all": OWN_FEATURES + US_MARKET_FEATURES + INTL_FEATURES + REGIME_FEATURES,
    # Same comparison (does international add to US?) with beta interactions on both sides.
    "own_us_x": OWN_FEATURES + [BETA] + US_MARKET_FEATURES + US_INTERACTIONS,
    "own_us_intl_x": OWN_FEATURES + [BETA] + US_MARKET_FEATURES + US_INTERACTIONS
                     + INTL_FEATURES + INTL_INTERACTIONS,
    # Robustness: 10 international markets instead of 7.
    "own_us_intl_ext": OWN_FEATURES + US_MARKET_FEATURES + INTL_FEATURES + EXTRA_INTL_FEATURES,
}
# The original 30 features. The dataset keeps exactly the rows where all of these (plus
# beta and the extra indexes) exist, so every feature set is evaluated on identical rows.
ALL_FEATURES = FEATURE_SETS["all"]
STORED_FEATURES = ALL_FEATURES + [BETA] + EXTRA_INTL_FEATURES


def add_interactions(df):
    """Add beta x index-return columns (computed on load, not stored)."""
    out = df.copy()
    for f in US_MARKET_FEATURES + INTL_FEATURES:
        out[f"beta_x_{f}"] = out[BETA] * out[f]
    return out


def _stack(frames):
    """{name: Date x Ticker frame} -> long frame indexed by (Date, Ticker)."""
    cols = {name: f.stack(future_stack=True) for name, f in frames.items()}
    out = pd.concat(cols, axis=1)
    out.index.names = ["Date", "Ticker"]
    return out


def own_stock_features(close, volume):
    """Per-stock price/volume features from wide (Date x Ticker) frames."""
    rets = close.pct_change(fill_method=None)
    feats = {
        "ret_1d": rets,
        "ret_5d": close.pct_change(5, fill_method=None),
        "ret_20d": close.pct_change(20, fill_method=None),
        "ma20_ratio": close / close.rolling(20).mean() - 1,
        "ma50_ratio": close / close.rolling(50).mean() - 1,
        "ma200_ratio": close / close.rolling(200).mean() - 1,
        "vol_20d": rets.rolling(20).std() * ANNUALIZE,
        "volume_ratio_20d": (volume / volume.rolling(20).mean()).replace([np.inf, -np.inf], np.nan),
    }
    return _stack(feats)


def stock_beta(close, benchmark, window=config.BETA_WINDOW):
    """Rolling beta of each stock's daily return to the benchmark's, using days <= t."""
    rets = close.pct_change(fill_method=None)
    b = benchmark.pct_change(fill_method=None)
    mean_xy = rets.mul(b, axis=0).rolling(window).mean()
    cov = mean_xy - rets.rolling(window).mean().mul(b.rolling(window).mean(), axis=0)
    var = b.rolling(window).var(ddof=0)
    return cov.div(var, axis=0)


def extra_index_features(index_prices, calendar):
    """1- and 5-day returns of the robustness-check indexes on the US calendar."""
    aligned = align_to_us_calendar(index_prices[config.EXTRA_INTL_INDEXES], calendar,
                                   limit=config.EXTRA_FFILL_LIMIT)
    feats = {}
    for idx in config.EXTRA_INTL_INDEXES:
        feats[f"{idx}_ret_1d"] = aligned[idx].pct_change(fill_method=None)
        feats[f"{idx}_ret_5d"] = aligned[idx].pct_change(5, fill_method=None)
    return pd.DataFrame(feats)


def market_features(aligned_index_prices):
    """Date-level features from index closes already aligned to the US calendar."""
    px = aligned_index_prices
    rets = px.pct_change(fill_method=None)
    feats = {}
    for idx in config.CORE_INDEXES:
        feats[f"{idx}_ret_1d"] = rets[idx]
        feats[f"{idx}_ret_5d"] = px[idx].pct_change(5, fill_method=None)

    bench = px[config.BENCHMARK]
    vol20 = rets.rolling(20).std() * ANNUALIZE
    ma200 = bench.rolling(200).mean()
    feats["mkt_vol_20d"] = vol20[config.BENCHMARK]
    feats["mkt_bull"] = (bench > ma200).astype(float).where(ma200.notna())
    feats["global_vol_20d"] = vol20[config.CORE_INDEXES].mean(axis=1, skipna=False)
    feats["global_dispersion_1d"] = rets[config.CORE_INDEXES].std(axis=1, skipna=False)
    return pd.DataFrame(feats)


def forward_labels(close, benchmark, horizon=config.HORIZON):
    """Forward excess return over `horizon` days and its binary outperformance label.

    label = 1 if the stock's forward return beats the benchmark's, else 0.
    label_end_date is the last date whose close the label depends on, used to purge
    training rows whose label overlaps the test period.
    """
    fwd_stock = close.shift(-horizon) / close - 1
    fwd_bench = benchmark.shift(-horizon) / benchmark - 1
    excess = fwd_stock.sub(fwd_bench, axis=0)
    label = (excess > 0).astype(float).where(excess.notna())
    out = _stack({"excess_return": excess, "label": label})
    end_dates = pd.Series(close.index, index=close.index).shift(-horizon)
    out["label_end_date"] = end_dates.reindex(out.index.get_level_values("Date")).to_numpy()
    return out


def build_dataset(close, volume, index_prices, calendar):
    """Assemble the modeling table: one row per (sample date, ticker).

    Samples every SAMPLE_EVERY-th US trading day within [START_DATE, END_DATE], and
    drops rows missing any stored feature so every feature set is evaluated on
    identical rows. `index_prices` must include the core and extra indexes.
    """
    close = close.reindex(calendar)
    volume = volume.reindex(calendar)
    aligned = align_to_us_calendar(index_prices[config.CORE_INDEXES], calendar)

    own = own_stock_features(close, volume)
    own[BETA] = stock_beta(close, aligned[config.BENCHMARK]).stack(future_stack=True)
    mkt = market_features(aligned).join(extra_index_features(index_prices, calendar))
    labels = forward_labels(close, aligned[config.BENCHMARK])

    df = own.join(labels).join(mkt, on="Date")

    window = calendar[(calendar >= config.START_DATE) & (calendar <= config.END_DATE)]
    sample_dates = window[::config.SAMPLE_EVERY]
    df = df[df.index.get_level_values("Date").isin(sample_dates)]
    df = df.dropna(subset=STORED_FEATURES + ["label"])
    df["label"] = df["label"].astype(int)
    df["mkt_bull"] = df["mkt_bull"].astype(int)
    return df.reset_index()
