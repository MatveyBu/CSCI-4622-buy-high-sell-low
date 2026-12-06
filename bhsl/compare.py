"""Compare feature sets: lift of each added feature group, with date-bootstrap CIs.

    python -m bhsl.compare [--n-boot 1000]

Reads results/<feature_set>/predictions.parquet for every feature set that has been
run and writes results/comparison/ (CSVs) and results/figures/ (PNGs).

Two AUCs are reported:
  * pooled AUC: one AUC over every test row. Rewards both picking which stocks beat
    the benchmark *and* predicting how many stocks beat it in a given week.
  * cross-sectional AUC (cs_auc): AUC within each date, averaged over dates. Only
    rewards ranking stocks against each other on the same day. Index features take the
    same value for every stock on a date, so they can only improve cs_auc through
    interactions with stock-level features (which logistic regression can't model).
"""

import argparse

import numpy as np
import pandas as pd

from bhsl import config
from bhsl.evaluate import VOL_REGIMES
from bhsl.features import INTL_FEATURES, OWN_FEATURES, REGIME_FEATURES, US_MARKET_FEATURES

# (new feature set, base feature set, what the difference measures)
COMPARISONS = [
    ("own_us", "own", "US market"),
    ("own_us_intl", "own_us", "International"),
    ("all", "own_us_intl", "Regime features"),
    ("own_us_intl", "own", "US + International"),
]
FEATURE_GROUPS = {
    "Own stock": OWN_FEATURES,
    "US market": US_MARKET_FEATURES,
    "International": INTL_FEATURES,
    "Regime": REGIME_FEATURES,
}
MODELS = ["logreg", "adaboost"]
SLICE_ORDER = {"volatility": VOL_REGIMES, "trend": ["bull", "bear"]}


# ---------------------------------------------------------------------------
# Weighted metrics. Bootstrap weights are integer resample counts per date, so a
# weighted metric on the full data equals the metric on the resampled data.

class SortedScores:
    """Labels and scores pre-sorted by score, so weighted AUC is O(n) per call."""

    def __init__(self, y, p):
        order = np.argsort(p, kind="mergesort")
        self.order = order
        p_sorted = np.asarray(p)[order]
        self.y = np.asarray(y)[order].astype(float)
        # Start index of each run of tied scores; ties count as half a correct pair.
        self.starts = np.flatnonzero(np.r_[True, p_sorted[1:] != p_sorted[:-1]])

    def auc(self, w=None):
        w = np.ones_like(self.y) if w is None else np.asarray(w, dtype=float)[self.order]
        pos = np.add.reduceat(w * self.y, self.starts)
        neg = np.add.reduceat(w * (1 - self.y), self.starts)
        total_pos, total_neg = pos.sum(), neg.sum()
        if total_pos == 0 or total_neg == 0:
            return np.nan
        neg_below = np.cumsum(neg) - neg
        return float((pos * (neg_below + 0.5 * neg)).sum() / (total_pos * total_neg))


def weighted_brier(y, p, w):
    return float(np.average((np.asarray(p) - np.asarray(y)) ** 2, weights=w))


def per_date_auc(dates, y, p):
    """AUC within each date (NaN where a date has only one class)."""
    df = pd.DataFrame({"Date": dates, "y": y, "p": p})
    out = {}
    for date, g in df.groupby("Date", sort=True):
        out[date] = SortedScores(g["y"].to_numpy(), g["p"].to_numpy()).auc()
    return pd.Series(out)


def date_bootstrap_weights(date_codes, n_dates, n_boot, rng):
    """Yield per-row weights: each date's count in a with-replacement resample of dates."""
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_dates, n_dates), minlength=n_dates)
        yield counts[date_codes], counts


# ---------------------------------------------------------------------------

def paired_lift(base, new, n_boot, rng):
    """Point estimates and bootstrap CIs for new-minus-base on identical rows.

    `base` and `new` are prediction frames already aligned row-for-row.
    """
    y = base["label"].to_numpy()
    p_base, p_new = base["prob"].to_numpy(), new["prob"].to_numpy()
    date_codes, uniq_dates = pd.factorize(base["Date"], sort=True)

    s_base, s_new = SortedScores(y, p_base), SortedScores(y, p_new)
    sq_base, sq_new = (p_base - y) ** 2, (p_new - y) ** 2
    cs_base = per_date_auc(base["Date"], y, p_base).reindex(uniq_dates).to_numpy()
    cs_new = per_date_auc(base["Date"], y, p_new).reindex(uniq_dates).to_numpy()
    cs_ok = ~(np.isnan(cs_base) | np.isnan(cs_new))
    cs_diff = np.where(cs_ok, cs_new - cs_base, 0.0)

    row = {
        "n": len(y), "n_dates": len(uniq_dates),
        "base_auc": s_base.auc(), "new_auc": s_new.auc(),
        "base_cs_auc": np.nanmean(cs_base), "new_cs_auc": np.nanmean(cs_new),
        "base_brier": sq_base.mean(), "new_brier": sq_new.mean(),
    }
    row["delta_auc"] = row["new_auc"] - row["base_auc"]
    row["delta_cs_auc"] = cs_diff[cs_ok].mean() if cs_ok.any() else np.nan
    row["delta_brier"] = row["new_brier"] - row["base_brier"]

    boots = {"delta_auc": [], "delta_cs_auc": [], "delta_brier": []}
    for w, counts in date_bootstrap_weights(date_codes, len(uniq_dates), n_boot, rng):
        boots["delta_auc"].append(s_new.auc(w) - s_base.auc(w))
        boots["delta_brier"].append(np.average(sq_new - sq_base, weights=w))
        cw = counts * cs_ok
        boots["delta_cs_auc"].append((cw * cs_diff).sum() / cw.sum() if cw.sum() else np.nan)

    for key, values in boots.items():
        values = np.asarray(values)
        row[f"{key}_lo"], row[f"{key}_hi"] = np.nanpercentile(values, [2.5, 97.5])
    # One-sided bootstrap p-value that the new set is no better (AUC: higher is better).
    row["p_auc_no_better"] = float(np.mean(np.asarray(boots["delta_auc"]) <= 0))
    row["p_cs_auc_no_better"] = float(np.mean(np.asarray(boots["delta_cs_auc"]) <= 0))
    return row


def load_predictions(feature_sets):
    preds = {}
    for fs in feature_sets:
        path = config.RESULTS_DIR / fs / "predictions.parquet"
        if path.exists():
            preds[fs] = (pd.read_parquet(path).sort_values(["model", "Date", "Ticker"])
                         .reset_index(drop=True))
    return preds


def slices(df):
    """(slice_type, slice, boolean mask) for overall, each regime, and each test year."""
    yield "overall", "all", np.ones(len(df), dtype=bool)
    for name in SLICE_ORDER["volatility"]:
        yield "volatility", name, (df["vol_regime"] == name).to_numpy()
    for name in SLICE_ORDER["trend"]:
        yield "trend", name, (df["trend_regime"] == name).to_numpy()
    for year in sorted(df["test_year"].unique()):
        yield "year", str(year), (df["test_year"] == year).to_numpy()


def lift_table(preds, n_boot, seed=config.SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for new_fs, base_fs, what in COMPARISONS:
        if new_fs not in preds or base_fs not in preds:
            continue
        for model in MODELS:
            base = preds[base_fs][preds[base_fs]["model"] == model].reset_index(drop=True)
            new = preds[new_fs][preds[new_fs]["model"] == model].reset_index(drop=True)
            if base.empty or new.empty:
                continue
            if not (base[["Date", "Ticker"]].equals(new[["Date", "Ticker"]])):
                raise ValueError(f"{base_fs} and {new_fs} predictions are not on identical rows")
            for slice_type, name, mask in slices(base):
                # Year slices are many and small; point estimates with fewer resamples.
                b = n_boot if slice_type != "year" else max(n_boot // 5, 100)
                row = paired_lift(base[mask], new[mask], b, rng)
                rows.append({"comparison": what, "new": new_fs, "base": base_fs, "model": model,
                             "slice_type": slice_type, "slice": name, **row})
    return pd.DataFrame(rows)


def importance_share_by_year(feature_set="all"):
    """Share of each feature group in total importance (|coef| for logreg), per year."""
    path = config.RESULTS_DIR / feature_set / "feature_importance_by_year.csv"
    if not path.exists():
        return pd.DataFrame()
    imp = pd.read_csv(path)
    rows = []
    for _, r in imp.iterrows():
        totals = {g: sum(abs(r[f]) for f in feats if f in r) for g, feats in FEATURE_GROUPS.items()}
        grand = sum(totals.values())
        rows.append({"model": r["model"], "test_year": int(r["test_year"]),
                     **{g: v / grand for g, v in totals.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures (PNG, slide-sized)

def plot_lift_by_slice(lift, comparison, metric, out_path):
    from bhsl import plotting as P

    sub = lift[(lift["comparison"] == comparison) & (lift["slice_type"].isin(["overall", "volatility", "trend"]))]
    if sub.empty:
        return
    labels = ["Overall"] + [f"{s.capitalize()} vol" for s in SLICE_ORDER["volatility"]] \
        + [s.capitalize() for s in SLICE_ORDER["trend"]]
    keys = [("overall", "all")] + [("volatility", s) for s in SLICE_ORDER["volatility"]] \
        + [("trend", s) for s in SLICE_ORDER["trend"]]
    x = np.arange(len(keys))
    width = 0.36

    fig, ax = P.new_figure()
    for i, model in enumerate(MODELS):
        m = sub[sub["model"] == model].set_index(["slice_type", "slice"])
        if m.empty:
            continue
        m = m.reindex(keys)
        vals = m[metric].to_numpy()
        err = np.vstack([vals - m[f"{metric}_lo"], m[f"{metric}_hi"] - vals])
        ax.bar(x + (i - 0.5) * width, vals, width - 0.04, color=P.MODEL_COLORS[model],
               label=P.MODEL_LABELS[model])
        ax.errorbar(x + (i - 0.5) * width, vals, yerr=err, fmt="none", ecolor=P.INK_2,
                    elinewidth=1.2, capsize=4)
    ax.axhline(0, color=P.INK_2, linewidth=1)
    ax.axvline(0.5, color=P.GRID, linewidth=1)
    ax.axvline(3.5, color=P.GRID, linewidth=1)
    ax.set_xticks(x, labels)
    name = {"delta_auc": "pooled AUC", "delta_cs_auc": "cross-sectional AUC"}[metric]
    P.style_axes(ax, f"Gain in {name} from adding {comparison} features", f"Δ {name} (95% CI)")
    P.legend(ax)
    P.save(fig, out_path)


def plot_headline(lift, out_path):
    """Overall AUC gain of each added feature group, both models, with 95% CIs."""
    from bhsl import plotting as P

    order = ["US market", "International", "Regime features"]
    sub = lift[(lift["slice_type"] == "overall") & lift["comparison"].isin(order)]
    if sub.empty:
        return
    y = np.arange(len(order))
    height = 0.36
    fig, ax = P.new_figure()
    for i, model in enumerate(MODELS):
        m = sub[sub["model"] == model].set_index("comparison").reindex(order)
        vals = m["delta_auc"].to_numpy()
        err = np.vstack([vals - m["delta_auc_lo"], m["delta_auc_hi"] - vals])
        pos = y + (i - 0.5) * height
        ax.barh(pos, vals, height - 0.04, color=P.MODEL_COLORS[model], label=P.MODEL_LABELS[model])
        ax.errorbar(vals, pos, xerr=err, fmt="none", ecolor=P.INK_2, elinewidth=1.2, capsize=4)
    ax.axvline(0, color=P.INK_2, linewidth=1)
    ax.set_yticks(y, ["+ US market\n(vs own stock)", "+ International\n(vs own + US)",
                      "+ Regime\n(vs own + US + intl)"])
    ax.invert_yaxis()
    P.style_axes(ax, "What each feature group adds to AUC (all test years)",
                 xlabel="Δ AUC (95% date-bootstrap CI)", grid_axis="x")
    ax.spines["bottom"].set_visible(False)
    P.legend(ax, loc="lower right")
    P.save(fig, out_path)


def plot_auc_by_year(by_year, model, out_path):
    from bhsl import plotting as P

    sub = by_year[by_year["model"] == model]
    if sub.empty:
        return
    fig, ax = P.new_figure()
    for fs in P.FEATURE_SET_COLORS:
        g = sub[sub["feature_set"] == fs].sort_values("test_year")
        if not g.empty:
            ax.plot(g["test_year"], g["auc"], color=P.FEATURE_SET_COLORS[fs], linewidth=2.5,
                    marker="o", markersize=6, label=P.FEATURE_SET_LABELS[fs])
    ax.axhline(0.5, color=P.INK_2, linewidth=1, linestyle="--")
    ax.text(sub["test_year"].min() - 0.4, 0.5, "chance ", color=P.INK_2, va="bottom", fontsize=12)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.08)
    for year, name in ((2008, "Financial crisis"), (2020, "COVID")):
        ax.axvspan(year - 0.5, year + 0.5, color=P.GRID, alpha=0.7, linewidth=0)
        ax.text(year, hi + (hi - lo) * 0.04, name, color=P.INK_2, ha="center", va="center", fontsize=12)
    P.style_axes(ax, f"Out-of-sample AUC by test year ({P.MODEL_LABELS[model]})", "AUC")
    P.legend(ax, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    P.save(fig, out_path)


def plot_importance_share(shares, model, out_path):
    from bhsl import plotting as P

    sub = shares[shares["model"] == model].sort_values("test_year")
    if sub.empty:
        return
    fig, ax = P.new_figure()
    groups = list(FEATURE_GROUPS)
    ax.stackplot(sub["test_year"], *[sub[g] for g in groups], labels=groups,
                 colors=[P.GROUP_COLORS[g] for g in groups], edgecolor=P.SURFACE, linewidth=2)
    for year in (2008, 2020):
        ax.axvline(year, color=P.INK, linewidth=1, linestyle=":")
    ax.set_ylim(0, 1)
    ax.set_xlim(sub["test_year"].min(), sub["test_year"].max())
    measure = "feature importance" if model == "adaboost" else "|coefficient|"
    P.style_axes(ax, f"Share of {measure} by feature group ({P.MODEL_LABELS[model]})", "Share")
    P.legend(ax, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    P.save(fig, out_path)


def plot_top_features(feature_set, model, out_path, top=12):
    from bhsl import plotting as P

    path = config.RESULTS_DIR / feature_set / "feature_importance.csv"
    if not path.exists():
        return
    imp = pd.read_csv(path, index_col=0)[model].abs().sort_values().tail(top)
    group_of = {f: g for g, feats in FEATURE_GROUPS.items() for f in feats}
    fig, ax = P.new_figure()
    colors = [P.GROUP_COLORS[group_of[f]] for f in imp.index]
    ax.barh([P.pretty_feature(f) for f in imp.index], imp.to_numpy(), color=colors, height=0.7)
    measure = "importance" if model == "adaboost" else "|standardized coefficient|"
    P.style_axes(ax, f"Top {top} features ({P.MODEL_LABELS[model]}, all features)",
                 xlabel=f"Mean {measure} across test years", grid_axis="x")
    ax.spines["bottom"].set_visible(False)
    shown = {group_of[f] for f in imp.index}
    P.patch_legend(ax, {g: P.GROUP_COLORS[g] for g in FEATURE_GROUPS if g in shown}, loc="lower right")
    P.save(fig, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boot", type=int, default=1000, help="date-bootstrap resamples")
    args = parser.parse_args()

    feature_sets = ["own", "own_us", "own_us_intl", "all"]
    preds = load_predictions(feature_sets)
    missing = [fs for fs in feature_sets if fs not in preds]
    if missing:
        print(f"Skipping feature sets with no results yet: {', '.join(missing)}")

    out_dir = config.RESULTS_DIR / "comparison"
    fig_dir = config.RESULTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    lift = lift_table(preds, args.n_boot)
    lift.to_csv(out_dir / "lift.csv", index=False)

    by_year = pd.concat([pd.read_csv(config.RESULTS_DIR / fs / "metrics_by_year.csv") for fs in preds],
                        ignore_index=True)
    shares = importance_share_by_year("all")
    if not shares.empty:
        shares.to_csv(out_dir / "importance_share_by_year.csv", index=False)

    plot_headline(lift, fig_dir / "headline_lift.png")
    plot_lift_by_slice(lift, "International", "delta_auc", fig_dir / "intl_lift_auc_by_regime.png")
    plot_lift_by_slice(lift, "US + International", "delta_auc", fig_dir / "global_lift_auc_by_regime.png")
    plot_lift_by_slice(lift, "International", "delta_cs_auc", fig_dir / "intl_lift_cs_auc_by_regime.png")
    plot_lift_by_slice(lift, "US market", "delta_auc", fig_dir / "us_lift_auc_by_regime.png")
    for model in MODELS:
        plot_auc_by_year(by_year, model, fig_dir / f"auc_by_year_{model}.png")
        if not shares.empty:
            plot_importance_share(shares, model, fig_dir / f"importance_share_{model}.png")
        plot_top_features("all", model, fig_dir / f"top_features_{model}.png")

    pd.set_option("display.width", 160)
    cols = ["comparison", "model", "slice", "base_auc", "new_auc", "delta_auc", "delta_auc_lo",
            "delta_auc_hi", "p_auc_no_better", "delta_cs_auc", "delta_cs_auc_lo", "delta_cs_auc_hi",
            "delta_brier"]
    shown = lift[lift["slice_type"].isin(["overall", "volatility", "trend"])]
    print(shown[cols].to_string(index=False, float_format="%.4f"))
    print(f"\nWrote {out_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
