"""Stretch goal: would trading on the predictions have made money after costs?

    python -m bhsl.backtest [--cost-bps 10]

Uses the saved walk-forward predictions (no retraining). Sample dates are 5 trading
days apart and each label covers the next 5 days, so holding periods are back to back
and never overlap. Three strategies, each rebalanced every sample date:

  * long_short: long the top 20% of stocks by predicted probability, short the bottom
    20%, equal weight. The benchmark cancels out, so this tests stock picking only.
  * top_vs_universe: the top 20% minus the equal-weighted average of all 113 stocks.
    Long-only stock picking, measured against our own universe, not NYA, so
    survivorship bias in the universe cancels out.
  * timing: when the model's average probability across stocks is above the training
    base rate, hold the equal-weighted universe and short NYA; otherwise the reverse.
    This tests the "how many stocks beat NYA this week" signal, which is where the
    market features helped.
  * always_long: hold the universe and short NYA every week. Not a model strategy:
    it's the bar `timing` has to clear. Our universe is stocks that survived in the
    S&P 500 until 2021, picked in hindsight, so it beats NYA on average for reasons no
    model could have known. Timing only shows skill if it beats always_long.

Costs: `cost_bps` per side, charged on turnover (the share of each leg's holdings
that changes). Flipping the timing position trades both legs twice.
"""

import argparse

import numpy as np
import pandas as pd

from bhsl import config
from bhsl import plotting as P

FEATURE_SETS = ["own", "own_us", "own_us_intl"]
MODELS = ["logreg", "adaboost"]
STRATEGIES = ["long_short", "top_vs_universe", "timing", "always_long"]
QUANTILE = 0.2
PERIODS_PER_YEAR = 252 / config.HORIZON


def _turnover(prev, cur):
    """Share of an equal-weighted basket replaced between two rebalances."""
    if prev is None:
        return 1.0
    return 1.0 - len(prev & cur) / len(cur)


def strategy_returns(preds, cost_bps=10.0, quantile=QUANTILE):
    """Per-period gross and net returns of each strategy for one model's predictions.

    `preds` must hold one model's rows plus that fold's majority-model probability
    (column `base_prob`, the training base rate).
    """
    cost = cost_bps / 1e4
    rows = []
    prev_long = prev_short = None
    prev_side = 0
    for date, g in preds.groupby("Date", sort=True):
        k = max(1, int(round(len(g) * quantile)))
        ranked = g.sort_values("prob", kind="mergesort")
        short, long = ranked.head(k), ranked.tail(k)
        long_set, short_set = set(long["Ticker"]), set(short["Ticker"])
        universe = g["excess_return"].mean()

        t_long, t_short = _turnover(prev_long, long_set), _turnover(prev_short, short_set)
        # Each changed name is one sell and one buy.
        ls_cost = 2 * cost * (t_long + t_short)
        top_cost = 2 * cost * t_long

        side = 1 if g["prob"].mean() > g["base_prob"].iloc[0] else -1
        # Opening costs one trade on each leg; a flip closes and reopens both legs.
        timing_cost = 2 * cost if prev_side == 0 else (4 * cost if side != prev_side else 0.0)

        ls_gross = long["excess_return"].mean() - short["excess_return"].mean()
        top_gross = long["excess_return"].mean() - universe
        timing_gross = side * universe
        always_cost = 2 * cost if prev_side == 0 else 0.0
        rows.append({
            "Date": date, "test_year": int(g["test_year"].iloc[0]),
            "vol_regime": g["vol_regime"].iloc[0], "trend_regime": g["trend_regime"].iloc[0],
            "long_short_gross": ls_gross, "long_short_net": ls_gross - ls_cost,
            "top_vs_universe_gross": top_gross, "top_vs_universe_net": top_gross - top_cost,
            "timing_gross": timing_gross, "timing_net": timing_gross - timing_cost,
            "always_long_gross": universe, "always_long_net": universe - always_cost,
            "turnover_long": t_long, "turnover_short": t_short, "timing_side": side,
        })
        prev_long, prev_short, prev_side = long_set, short_set, side
    return pd.DataFrame(rows)


def summarize(r):
    """Annualized performance of a per-period return series."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    mean, sd = r.mean(), r.std(ddof=1)
    return {
        "periods": n,
        "ann_return": mean * PERIODS_PER_YEAR,
        "ann_vol": sd * np.sqrt(PERIODS_PER_YEAR),
        "sharpe": mean / sd * np.sqrt(PERIODS_PER_YEAR) if sd > 0 else np.nan,
        "t_stat": mean / (sd / np.sqrt(n)) if sd > 0 else np.nan,
        "hit_rate": float((r > 0).mean()),
        "cumulative": float(np.prod(1 + r) - 1),
    }


def load(feature_set):
    path = config.RESULTS_DIR / feature_set / "predictions.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    base = (df[df["model"] == "majority"].groupby("Date")["prob"].first().rename("base_prob"))
    return df[df["model"].isin(MODELS)].join(base, on="Date")


def run_all(cost_bps):
    periods, summary = [], []
    for fs in FEATURE_SETS:
        df = load(fs)
        if df is None:
            print(f"  skipping {fs}: no predictions")
            continue
        for model in MODELS:
            r = strategy_returns(df[df["model"] == model], cost_bps)
            r.insert(0, "model", model)
            r.insert(0, "feature_set", fs)
            periods.append(r)
            for strat in STRATEGIES:
                for kind in ("gross", "net"):
                    s = summarize(r[f"{strat}_{kind}"])
                    # Cost per side at which the strategy would break even.
                    drag = (r[f"{strat}_gross"] - r[f"{strat}_net"]).mean()
                    breakeven = (cost_bps * r[f"{strat}_gross"].mean() / drag
                                 if drag > 0 and strat != "always_long" else np.nan)
                    summary.append({"feature_set": fs, "model": model, "strategy": strat,
                                    "returns": kind, "cost_bps": cost_bps if kind == "net" else 0,
                                    **s, "breakeven_cost_bps": breakeven,
                                    "avg_turnover_long": r["turnover_long"].mean()})
    return pd.concat(periods, ignore_index=True), pd.DataFrame(summary)


# ---------------------------------------------------------------------------
# Figures

def plot_cumulative(periods, strategy, out_path, title):
    sub = periods[periods["feature_set"] == "own_us_intl"]
    if sub.empty:
        return
    fig, ax = P.new_figure()
    for model in MODELS:
        g = sub[sub["model"] == model].sort_values("Date")
        for kind, style in (("gross", "--"), ("net", "-")):
            curve = (1 + g[f"{strategy}_{kind}"]).cumprod() - 1
            ax.plot(g["Date"], 100 * curve, color=P.MODEL_COLORS[model], linestyle=style,
                    linewidth=2.2 if kind == "net" else 1.4,
                    label=f"{P.MODEL_LABELS[model]}, {'after' if kind == 'net' else 'before'} costs")
    if strategy == "timing":
        g = sub[sub["model"] == MODELS[0]].sort_values("Date")
        curve = (1 + g["always_long_net"]).cumprod() - 1
        ax.plot(g["Date"], 100 * curve, color=P.INK_2, linewidth=2, linestyle=":",
                label="Always long (survivorship bias, no model)")
    ax.axhline(0, color=P.INK_2, linewidth=1)
    for year in (2008, 2020):
        ax.axvspan(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"), color=P.GRID,
                   alpha=0.6, linewidth=0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0%")
    P.style_axes(ax, title, "Cumulative return")
    P.legend(ax, loc="upper left", ncols=2, fontsize=12)
    P.save(fig, out_path)


START_DOLLARS = 10_000


def _dollar_curves(periods, model="logreg", feature_set="own_us_intl", strategy="long_short"):
    g = periods[(periods["feature_set"] == feature_set) & (periods["model"] == model)]
    g = g.sort_values("Date")
    start = g["Date"].iloc[0] - pd.Timedelta(days=7)
    dates = pd.concat([pd.Series([start]), g["Date"]], ignore_index=True)
    curves = {}
    for kind in ("gross", "net"):
        wealth = START_DOLLARS * (1 + g[f"{strategy}_{kind}"]).cumprod()
        curves[kind] = np.concatenate([[START_DOLLARS], wealth.to_numpy()])
    return dates, curves


def _money(v):
    return f"${v / 1000:,.0f}k" if v >= 20_000 else f"${v / 1000:,.1f}k"


def _dollar_axes(ax, dates, curves, cost_bps):
    """Axes, crash shading and annotations shared by the static and animated versions."""
    ax.set_xlim(dates.iloc[0], dates.iloc[-1] + pd.Timedelta(days=700))
    ax.set_ylim(0, max(curves["gross"].max(), START_DOLLARS) * 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v / 1000:,.0f}k" if v else "$0")
    ax.axhline(START_DOLLARS, color=P.INK_2, linewidth=1, linestyle=":")
    ax.text(pd.Timestamp("2013-01-01"), START_DOLLARS * 0.88, "$10k starting money (break even)",
            color=P.INK_2, fontsize=11, va="top")
    ax.axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-30"), color=P.GRID, alpha=0.8,
               linewidth=0)
    ax.text(pd.Timestamp("2009-02-01"), ax.get_ylim()[1] * 0.97, "2008–09 crash:\nmost of the gain",
            color=P.INK_2, fontsize=11, ha="center", va="top")
    P.style_axes(ax, f"$10,000 traded on our model's picks, 2006–2021 (cost {cost_bps:g} bps per trade)",
                 "Portfolio value")


def plot_dollars(periods, out_path, cost_bps):
    """Slide version of the long-short backtest: what $10,000 would have become."""
    if periods[periods["feature_set"] == "own_us_intl"].empty:
        return
    dates, curves = _dollar_curves(periods)
    fig, ax = P.new_figure()
    _dollar_axes(ax, dates, curves, cost_bps)
    styles = {"gross": (P.BLUE, "Before trading costs"), "net": (P.ORANGE, "After trading costs")}
    for kind, (color, label) in styles.items():
        ax.plot(dates, curves[kind], color=color, linewidth=2.4)
        end = curves[kind][-1]
        ax.annotate(f"{label}\n{_money(end)}", (dates.iloc[-1], end), xytext=(10, 0),
                    textcoords="offset points", va="center", color=P.INK, fontsize=13)
    P.save(fig, out_path)


def animate_dollars(periods, out_path, cost_bps, frames=150, fps=20):
    """Animated GIF of `plot_dollars`: both lines draw in over time, values ticking up."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    if periods[periods["feature_set"] == "own_us_intl"].empty:
        return
    dates, curves = _dollar_curves(periods)
    fig, ax = P.new_figure()
    _dollar_axes(ax, dates, curves, cost_bps)
    styles = {"gross": (P.BLUE, "Before trading costs"), "net": (P.ORANGE, "After trading costs")}
    lines, labels = {}, {}
    for kind, (color, _) in styles.items():
        (lines[kind],) = ax.plot([], [], color=color, linewidth=2.4)
        labels[kind] = ax.annotate("", (dates.iloc[0], START_DOLLARS), xytext=(10, 0),
                                   textcoords="offset points", va="center", color=P.INK, fontsize=13)
    n = len(dates)
    # Hold the final frame for ~2 seconds before the GIF loops.
    stops = list(np.linspace(2, n, frames).astype(int)) + [n] * (2 * fps)

    def draw(i):
        stop = stops[i]
        for kind, (_, label) in styles.items():
            lines[kind].set_data(dates.iloc[:stop], curves[kind][:stop])
            value = curves[kind][stop - 1]
            labels[kind].xy = (dates.iloc[stop - 1], value)
            labels[kind].set_text(f"{label}\n{_money(value)}")
        return [*lines.values(), *labels.values()]

    draw(len(stops) - 1)  # lay out with the widest end labels in place
    fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=len(stops), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=100)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote {out_path.name}")


def plot_sharpe(summary, out_path, cost_bps):
    """Net Sharpe ratio of each strategy and feature set, both models."""
    import matplotlib.pyplot as plt

    sub = summary[summary["returns"] == "net"]
    if sub.empty:
        return
    titles = {"long_short": "Long-short\n(top vs bottom)",
              "top_vs_universe": "Long-only\n(top vs all)",
              "timing": "Timing\n(stocks vs NYA)",
              "always_long": "Always long\n(no model)"}
    fs_labels = {"own": "Own", "own_us": "+US", "own_us_intl": "+Intl"}
    fig, axes = plt.subplots(1, len(STRATEGIES), figsize=P.SLIDE_SIZE, sharey=True)
    x = np.arange(len(FEATURE_SETS))
    width = 0.36
    for ax, strat in zip(axes, STRATEGIES):
        s = sub[sub["strategy"] == strat]
        for i, model in enumerate(MODELS):
            m = s[s["model"] == model].set_index("feature_set").reindex(FEATURE_SETS)
            ax.bar(x + (i - 0.5) * width, m["sharpe"], width - 0.04, color=P.MODEL_COLORS[model],
                   label=P.MODEL_LABELS[model])
        ax.axhline(0, color=P.INK_2, linewidth=1)
        ax.set_xticks(x, [fs_labels[f] for f in FEATURE_SETS], fontsize=12)
        P.style_axes(ax, titles[strat])
        ax.title.set_fontsize(13)
    axes[0].set_ylabel(f"Sharpe ratio after {cost_bps:g} bps/side costs", color=P.INK_2)
    fig.suptitle("Would it have made money? (2006–2021, weekly rebalancing)", x=0.02, ha="left",
                 color=P.INK, fontsize=18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False, labelcolor=P.INK_2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    P.save(fig, out_path, layout=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cost-bps", type=float, default=10.0, help="trading cost per side, in basis points")
    args = parser.parse_args()

    periods, summary = run_all(args.cost_bps)
    out_dir = config.RESULTS_DIR / "backtest"
    fig_dir = config.RESULTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    periods.to_csv(out_dir / "period_returns.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)

    plot_sharpe(summary, fig_dir / "backtest_sharpe.png", args.cost_bps)
    plot_dollars(periods, fig_dir / "backtest_10k.png", args.cost_bps)
    animate_dollars(periods, fig_dir / "backtest_10k.gif", args.cost_bps)
    plot_cumulative(periods, "long_short", fig_dir / "backtest_long_short.png",
                    "Long top 20%, short bottom 20% (own + US + international)")
    plot_cumulative(periods, "timing", fig_dir / "backtest_timing.png",
                    "Timing: hold our stocks vs NYA when the model expects them to win")

    pd.set_option("display.width", 200)
    cols = ["feature_set", "model", "strategy", "returns", "ann_return", "ann_vol", "sharpe",
            "t_stat", "hit_rate", "cumulative", "breakeven_cost_bps", "avg_turnover_long"]
    print(summary[cols].to_string(index=False, float_format="%.4f"))
    print(f"\nWrote {out_dir} and figures")


if __name__ == "__main__":
    main()
