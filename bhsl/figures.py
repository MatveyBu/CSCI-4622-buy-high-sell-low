"""Data and method figures for the presentation (no experiment results needed).

    python -m bhsl.figures

Writes PNGs to results/figures/. Results figures come from `python -m bhsl.compare`.
"""

import argparse

import numpy as np
import pandas as pd

from bhsl import config
from bhsl import plotting as P
from bhsl.data import align_to_us_calendar, load_index_prices, us_calendar
from bhsl.features import market_features

INDEX_NAMES = {
    "NYA": "NYSE Composite", "IXIC": "Nasdaq", "GSPTSE": "TSX (Canada)", "GDAXI": "DAX (Germany)",
    "N225": "Nikkei (Japan)", "HSI": "Hang Seng (HK)", "SSMI": "SMI (Switzerland)",
    "N100": "Euronext 100", "KS11": "KOSPI (Korea)", "000001.SS": "Shanghai", "399001.SZ": "Shenzhen",
    "NSEI": "Nifty 50 (India)", "TWII": "TAIEX (Taiwan)", "J203.JO": "JSE (S. Africa)",
}


def _market_frame():
    """Daily NYA close, regime features and index returns on the US calendar, 2000+."""
    prices = load_index_prices()
    cal = us_calendar(prices)
    aligned = align_to_us_calendar(prices, cal)
    mkt = market_features(aligned)
    mkt["NYA_close"] = aligned[config.BENCHMARK]
    window = (mkt.index >= config.START_DATE) & (mkt.index <= config.END_DATE)
    return mkt[window], aligned.pct_change(fill_method=None)[window]


def index_coverage(out_path):
    """Which indexes have data when, with the modeling window and the 9 indexes used."""
    all_indexes = list(INDEX_NAMES)
    prices = load_index_prices(indexes=all_indexes)
    order = config.CORE_INDEXES + [i for i in all_indexes if i not in config.CORE_INDEXES]

    fig, ax = P.new_figure()
    for row, idx in enumerate(reversed(order)):
        s = prices[idx].dropna()
        used = idx in config.CORE_INDEXES
        color = (P.ORANGE if idx in config.US_INDEXES else P.AQUA) if used else P.GRID
        ax.barh(row, s.index.max() - s.index.min(), left=s.index.min(), height=0.6, color=color,
                zorder=2)
    ax.axvspan(pd.Timestamp(config.START_DATE), pd.Timestamp(config.END_DATE), color=P.BLUE,
               alpha=0.08, linewidth=0, zorder=0)
    ax.text(pd.Timestamp("2010-09-01"), -1.1, "Modeling window 2000–2021",
            color=P.BLUE, ha="center", va="center")
    ax.set_yticks(range(len(order)), [INDEX_NAMES[i] for i in reversed(order)])
    ax.set_ylim(-1.6, len(order) - 0.5)
    P.style_axes(ax, "Kaggle index data: 14 markets, 9 used as features", grid_axis="x")
    ax.spines["bottom"].set_visible(False)
    P.patch_legend(ax, {"US (benchmark + context)": P.ORANGE, "International (used)": P.AQUA,
                        "Not used (short or patchy history)": P.GRID},
                   loc="lower left", bbox_to_anchor=(0, 0.04), fontsize=12)
    P.save(fig, out_path)


def regimes_timeline(mkt, out_path):
    """NYA with bear periods shaded, and the volatility tercile underneath."""
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=P.SLIDE_SIZE, sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2]})
    bear = mkt["mkt_bull"] == 0
    ax.plot(mkt.index, mkt["NYA_close"], color=P.INK, linewidth=1.5)
    ax.fill_between(mkt.index, 0, 1, where=bear, transform=ax.get_xaxis_transform(),
                    color=P.ORANGE, alpha=0.18, linewidth=0, label="Bear: NYA below its 200-day MA")
    P.style_axes(ax, "Market regimes, 2000–2021", "NYSE Composite")
    P.legend(ax, loc="upper left")

    # Display cutoffs over the whole window; experiments use training-period cutoffs per fold.
    vol = mkt["mkt_vol_20d"]
    lo, hi = vol.quantile([1 / 3, 2 / 3])
    ax2.plot(vol.index, vol, color=P.BLUE, linewidth=1.2)
    for cut in (lo, hi):
        ax2.axhline(cut, color=P.INK_2, linewidth=1, linestyle="--")
    ax2.text(vol.index[-1], hi, " high", color=P.INK_2, va="bottom")
    ax2.text(vol.index[-1], lo, " low", color=P.INK_2, va="top")
    P.style_axes(ax2, ylabel="20-day vol")
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    P.save(fig, out_path)


def correlation_by_regime(mkt, rets, out_path):
    """Correlation of daily index returns in low- vs high-volatility periods."""
    import matplotlib.pyplot as plt

    vol = mkt["mkt_vol_20d"]
    lo, hi = vol.quantile([1 / 3, 2 / 3])
    idx = config.CORE_INDEXES
    names = [INDEX_NAMES[i].split(" (")[0] for i in idx]
    panels = [("Low volatility", rets.loc[vol <= lo, idx].corr()),
              ("High volatility", rets.loc[vol >= hi, idx].corr())]

    fig, axes = plt.subplots(1, 2, figsize=P.SLIDE_SIZE, layout="constrained")
    for k, (ax, (title, corr)) in enumerate(zip(axes, panels)):
        im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(idx)):
            for j in range(len(idx)):
                v = corr.iloc[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                        color=P.SURFACE if v > 0.6 else P.INK)
        ax.set_xticks(range(len(idx)), names, rotation=60, ha="right", fontsize=11)
        ax.set_yticks(range(len(idx)), names if k == 0 else [], fontsize=11)
        ax.tick_params(length=0, colors=P.INK_2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        mean_off = corr.to_numpy()[~np.eye(len(idx), dtype=bool)].mean()
        ax.set_title(f"{title}\nmean correlation {mean_off:.2f}", color=P.INK, fontsize=15)
    cbar = fig.colorbar(im, ax=axes, shrink=0.7)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=P.INK_2, length=0)
    fig.suptitle("Markets move together more when volatility is high", x=0.02, ha="left",
                 color=P.INK, fontsize=18)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path.name}")


def walk_forward_diagram(out_path):
    """Expanding-window splits: train on all earlier years, test on the next."""
    first, last = config.FIRST_TEST_YEAR, 2021
    years = list(range(first, last + 1))
    fig, ax = P.new_figure()
    for row, year in enumerate(reversed(years)):
        ax.barh(row, year - 2000, left=2000, height=0.7, color=P.BLUE)
        ax.barh(row, 1, left=year, height=0.7, color=P.ORANGE)
    ax.set_yticks(range(len(years)), [f"Fold {y}" for y in reversed(years)], fontsize=11)
    ax.set_xticks(range(2000, last + 2, 2))
    ax.set_xlim(2000, last + 1)
    P.style_axes(ax, "Walk-forward validation: never train on the future", grid_axis="x")
    ax.spines["bottom"].set_visible(False)
    P.patch_legend(ax, {"Train (all earlier years)": P.BLUE, "Test (next year)": P.ORANGE},
                   loc="upper right")
    P.save(fig, out_path)


def base_rate_over_time(out_path):
    """Share of stocks beating NYA each sample week."""
    if not config.DATASET.exists():
        return
    df = pd.read_parquet(config.DATASET)
    weekly = df.groupby("Date")["label"].mean()
    fig, ax = P.new_figure()
    ax.plot(weekly.index, weekly, color=P.BLUE, alpha=0.3, linewidth=1, label="Each week")
    ax.plot(weekly.index, weekly.rolling(26, center=True).mean(), color=P.BLUE, linewidth=2.5,
            label="26-week average")
    ax.axhline(0.5, color=P.INK_2, linewidth=1, linestyle="--")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    P.style_axes(ax, "Share of our stocks that beat the NYSE Composite over the next 5 days",
                 "Share outperforming")
    P.legend(ax, loc="lower left", ncols=2)
    P.save(fig, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    out = config.RESULTS_DIR / "figures"
    mkt, rets = _market_frame()
    index_coverage(out / "data_index_coverage.png")
    regimes_timeline(mkt, out / "method_regimes_timeline.png")
    correlation_by_regime(mkt, rets, out / "method_correlation_by_regime.png")
    walk_forward_diagram(out / "method_walk_forward.png")
    base_rate_over_time(out / "data_base_rate_over_time.png")


if __name__ == "__main__":
    main()
