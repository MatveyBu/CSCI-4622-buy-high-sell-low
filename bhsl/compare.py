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
    interactions with stock-level features (which logistic regression can't model
    unless they are given as features, as in the *_x feature sets).

Also written:
  * regime_difference.csv: is a feature group's gain bigger in one regime than another
    (high minus low volatility, bear minus bull)? Tested directly, not by eyeballing
    two separate CIs.
  * vs_majority.csv: accuracy and AUC against always predicting the training base rate.
  * calibration.csv: predicted vs observed outperformance rate by probability decile.
p-values are one-sided date-bootstrap p-values ((k+1)/(B+1), so never exactly 0);
q-values are Benjamini-Hochberg adjusted across every overall and regime test in a table.
"""

import argparse

import numpy as np
import pandas as pd

from bhsl import config
from bhsl.evaluate import VOL_REGIMES
from bhsl.features import INTL_FEATURES, OWN_FEATURES, REGIME_FEATURES, US_MARKET_FEATURES

# (new results dir, base results dir, what the difference measures)
COMPARISONS = [
    ("own_us", "own", "US market"),
    ("own_us_intl", "own_us", "International"),
    ("all", "own_us_intl", "Regime features"),
    ("own_us_intl", "own", "US + International"),
    # Follow-ups.
    ("own_us_intl_x", "own_us_x", "International (with interactions)"),
    ("own_us_intl_x", "own_us_intl", "Beta interactions"),
    ("own_us_intl_ext", "own_us", "International (10 markets)"),
    ("own_us_intl_per_regime", "own_us_intl", "Per-regime models"),
]
RESULT_DIRS = ["own", "own_us", "own_us_intl", "all", "own_us_x", "own_us_intl_x",
               "own_us_intl_ext", "own_us_intl_per_regime"]
# Regime contrasts tested directly: (slice column, regime, minus regime).
REGIME_CONTRASTS = [("vol_regime", "high", "low"), ("trend_regime", "bear", "bull")]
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
    row["p_auc_no_better"] = boot_p(boots["delta_auc"])
    row["p_cs_auc_no_better"] = boot_p(boots["delta_cs_auc"])
    return row


def boot_p(values, two_sided=False):
    """Bootstrap p-value that the true difference is <= 0 (or == 0 if two-sided)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    le, ge = (np.sum(v <= 0) + 1) / (len(v) + 1), (np.sum(v >= 0) + 1) / (len(v) + 1)
    return float(min(1.0, 2 * min(le, ge))) if two_sided else float(le)


def bh_adjust(p):
    """Benjamini-Hochberg q-values (false discovery rate), same order as `p`."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def regime_difference(base, new, regime_col, a, b, n_boot, rng):
    """Gain in regime `a` minus gain in regime `b`, with a shared date bootstrap.

    Each date sits in exactly one regime, so resampling all dates and recomputing both
    gains on the same resample gives the sampling distribution of the difference.
    """
    y = base["label"].to_numpy()
    p_base, p_new = base["prob"].to_numpy(), new["prob"].to_numpy()
    date_codes, uniq = pd.factorize(base["Date"], sort=True)
    masks = {r: (base[regime_col] == r).to_numpy() for r in (a, b)}
    scores = {r: (SortedScores(y[m], p_base[m]), SortedScores(y[m], p_new[m]))
              for r, m in masks.items()}

    def gain(r, w=None):
        sb, sn = scores[r]
        wr = None if w is None else w[masks[r]]
        return sn.auc(wr) - sb.auc(wr)

    gains = {r: gain(r) for r in (a, b)}
    diffs = [gain(a, w) - gain(b, w)
             for w, _ in date_bootstrap_weights(date_codes, len(uniq), n_boot, rng)]
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {f"gain_{a}": gains[a], f"gain_{b}": gains[b], "difference": gains[a] - gains[b],
            "difference_lo": lo, "difference_hi": hi, "p_two_sided": boot_p(diffs, two_sided=True),
            "n_dates": len(uniq)}


def load_predictions(result_dirs):
    preds = {}
    for fs in result_dirs:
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
            base, new = _paired(preds, base_fs, new_fs, model)
            if base is None:
                continue
            for slice_type, name, mask in slices(base):
                # Year slices are many and small; point estimates with fewer resamples.
                b = n_boot if slice_type != "year" else max(n_boot // 5, 100)
                row = paired_lift(base[mask], new[mask], b, rng)
                rows.append({"comparison": what, "new": new_fs, "base": base_fs, "model": model,
                             "slice_type": slice_type, "slice": name, **row})
    out = pd.DataFrame(rows)
    return add_q(out, "p_auc_no_better", "q_auc")


def add_q(table, p_col, q_col):
    """BH q-values over the overall and regime rows (year rows are descriptive only)."""
    table[q_col] = np.nan
    if table.empty:
        return table
    tested = table["slice_type"].isin(["overall", "volatility", "trend"]) \
        if "slice_type" in table else np.ones(len(table), dtype=bool)
    table.loc[tested, q_col] = bh_adjust(table.loc[tested, p_col].to_numpy())
    return table


def _paired(preds, base_fs, new_fs, model, base_model=None):
    base = preds[base_fs][preds[base_fs]["model"] == (base_model or model)].reset_index(drop=True)
    new = preds[new_fs][preds[new_fs]["model"] == model].reset_index(drop=True)
    if base.empty or new.empty:
        return None, None
    if not base[["Date", "Ticker"]].equals(new[["Date", "Ticker"]]):
        raise ValueError(f"{base_fs} and {new_fs} predictions are not on identical rows")
    return base, new


def regime_difference_table(preds, n_boot, seed=config.SEED):
    rng = np.random.default_rng(seed + 1)
    rows = []
    for new_fs, base_fs, what in COMPARISONS:
        if new_fs not in preds or base_fs not in preds:
            continue
        for model in MODELS:
            base, new = _paired(preds, base_fs, new_fs, model)
            if base is None:
                continue
            for col, a, b in REGIME_CONTRASTS:
                r = regime_difference(base, new, col, a, b, n_boot, rng)
                rows.append({"comparison": what, "model": model, "contrast": f"{a} - {b}",
                             "gain_a": r[f"gain_{a}"], "gain_b": r[f"gain_{b}"],
                             **{k: v for k, v in r.items() if not k.startswith("gain_")}})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_two_sided"] = bh_adjust(out["p_two_sided"].to_numpy())
    return out


def vs_majority_table(preds, n_boot, seed=config.SEED):
    """Accuracy and AUC of each model minus the majority (training base rate) baseline."""
    rng = np.random.default_rng(seed + 2)
    rows = []
    for fs, df in preds.items():
        for model in MODELS:
            base, new = _paired(preds, fs, fs, model, base_model="majority")
            if base is None:
                continue
            for slice_type, name, mask in slices(base):
                if slice_type == "year":
                    continue
                b, n = base[mask], new[mask]
                correct_b = ((b["prob"] >= 0.5).astype(int) == b["label"]).to_numpy(float)
                correct_n = ((n["prob"] >= 0.5).astype(int) == n["label"]).to_numpy(float)
                diff = correct_n - correct_b
                codes, uniq = pd.factorize(b["Date"], sort=True)
                boots = [np.average(diff, weights=w)
                         for w, _ in date_bootstrap_weights(codes, len(uniq), n_boot, rng)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                rows.append({"feature_set": fs, "model": model, "slice_type": slice_type,
                             "slice": name, "n": int(mask.sum()),
                             "majority_accuracy": correct_b.mean(), "accuracy": correct_n.mean(),
                             "delta_accuracy": diff.mean(), "delta_accuracy_lo": lo,
                             "delta_accuracy_hi": hi, "p_acc_no_better": boot_p(boots),
                             "share_predicted_outperform": float((n["prob"] >= 0.5).mean())})
    out = pd.DataFrame(rows)
    return add_q(out, "p_acc_no_better", "q_acc") if not out.empty else out


def calibration_table(preds, feature_set, bins=10):
    """Mean predicted probability vs observed outperformance rate, by probability decile."""
    rows = []
    df = preds.get(feature_set)
    if df is None:
        return pd.DataFrame()
    for model in MODELS:
        g = df[df["model"] == model]
        if g.empty:
            continue
        decile = pd.qcut(g["prob"].rank(method="first"), bins, labels=False)
        for k, part in g.groupby(decile):
            rows.append({"feature_set": feature_set, "model": model, "bin": int(k),
                         "n": len(part), "mean_predicted": part["prob"].mean(),
                         "observed_rate": part["label"].mean(),
                         "min_predicted": part["prob"].min(), "max_predicted": part["prob"].max()})
    out = pd.DataFrame(rows)
    if not out.empty:
        gap = (out["mean_predicted"] - out["observed_rate"]).abs() * out["n"]
        ece = gap.groupby(out["model"]).sum() / out.groupby("model")["n"].sum()
        out["ece"] = out["model"].map(ece)
    return out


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


def plot_calibration(cal, out_path):
    """Reliability diagram: predicted probability vs observed rate, by decile."""
    from bhsl import plotting as P

    if cal.empty:
        return
    fig, ax = P.new_figure()
    lo = min(cal["mean_predicted"].min(), cal["observed_rate"].min()) - 0.01
    hi = max(cal["mean_predicted"].max(), cal["observed_rate"].max()) + 0.01
    ax.plot([lo, hi], [lo, hi], color=P.INK_2, linewidth=1, linestyle="--")
    at = lo + 0.85 * (hi - lo)
    ax.text(at + 0.004, at, "perfectly calibrated", color=P.INK_2, ha="left", va="top", fontsize=12)
    for model in MODELS:
        g = cal[cal["model"] == model]
        if g.empty:
            continue
        ax.plot(g["mean_predicted"], g["observed_rate"], color=P.MODEL_COLORS[model], linewidth=2,
                marker="o", markersize=8, markeredgecolor=P.SURFACE, markeredgewidth=2,
                label=f"{P.MODEL_LABELS[model]} (ECE {g['ece'].iloc[0]:.3f})")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    pct = lambda v, _: f"{v:.0%}"
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    P.style_axes(ax, "Calibration: predicted vs actual outperformance rate",
                 "Observed share outperforming", "Mean predicted probability (each dot = 10% of "
                 "predictions, own + US + intl)", grid_axis="both")
    P.legend(ax, loc="upper left")
    P.save(fig, out_path)


def plot_vs_majority(vsm, feature_set, out_path):
    """Accuracy minus always-predict-the-base-rate, overall and by regime."""
    from bhsl import plotting as P

    sub = vsm[vsm["feature_set"] == feature_set]
    if sub.empty:
        return
    keys = [("overall", "all")] + [("volatility", s) for s in SLICE_ORDER["volatility"]] \
        + [("trend", s) for s in SLICE_ORDER["trend"]]
    labels = ["Overall"] + [f"{s.capitalize()} vol" for s in SLICE_ORDER["volatility"]] \
        + [s.capitalize() for s in SLICE_ORDER["trend"]]
    x = np.arange(len(keys))
    width = 0.36
    fig, ax = P.new_figure()
    for i, model in enumerate(MODELS):
        m = sub[sub["model"] == model].set_index(["slice_type", "slice"]).reindex(keys)
        vals = 100 * m["delta_accuracy"].to_numpy()
        err = 100 * np.vstack([m["delta_accuracy"] - m["delta_accuracy_lo"],
                               m["delta_accuracy_hi"] - m["delta_accuracy"]])
        ax.bar(x + (i - 0.5) * width, vals, width - 0.04, color=P.MODEL_COLORS[model],
               label=P.MODEL_LABELS[model])
        ax.errorbar(x + (i - 0.5) * width, vals, yerr=err, fmt="none", ecolor=P.INK_2,
                    elinewidth=1.2, capsize=4)
    ax.axhline(0, color=P.INK_2, linewidth=1)
    ax.axvline(0.5, color=P.GRID, linewidth=1)
    ax.axvline(3.5, color=P.GRID, linewidth=1)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}".replace("-", "\u2212") if v else "0")
    P.style_axes(ax, "Accuracy vs always predicting the majority class (own + US + intl)",
                 "Accuracy gain, percentage points (95% CI)")
    P.legend(ax)
    P.save(fig, out_path)


def plot_regime_difference(rd, out_path,
                           comparisons=("US market", "International", "US + International",
                                        "International (with interactions)")):
    """Forest plot: gain in high-vol minus low-vol, and bear minus bull, with 95% CIs."""
    from bhsl import plotting as P
    import matplotlib.pyplot as plt

    sub = rd[rd["comparison"].isin(comparisons)]
    if sub.empty:
        return
    comparisons = [c for c in comparisons if c in set(sub["comparison"])]
    fig, axes = plt.subplots(1, 2, figsize=P.SLIDE_SIZE, sharey=True)
    y = np.arange(len(comparisons))
    height = 0.36
    for ax, contrast, title in zip(axes, ["high - low", "bear - bull"],
                                   ["High minus low volatility", "Bear minus bull market"]):
        for i, model in enumerate(MODELS):
            m = sub[(sub["model"] == model) & (sub["contrast"] == contrast)] \
                .set_index("comparison").reindex(comparisons)
            vals = m["difference"].to_numpy()
            err = np.vstack([vals - m["difference_lo"], m["difference_hi"] - vals])
            pos = y + (i - 0.5) * height
            ax.errorbar(vals, pos, xerr=err, fmt="o", color=P.MODEL_COLORS[model], ecolor=P.MODEL_COLORS[model],
                        markersize=8, elinewidth=2, capsize=0,
                        label=P.MODEL_LABELS[model] if contrast == "high - low" else None)
        ax.axvline(0, color=P.INK_2, linewidth=1)
        P.style_axes(ax, title, xlabel="Difference in Δ AUC (95% CI)", grid_axis="x")
        ax.title.set_fontsize(15)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(y, [f"+ {c}" for c in comparisons])
    axes[0].invert_yaxis()
    fig.suptitle("Is the gain from each feature group bigger in stressed markets?", x=0.02,
                 ha="left", color=P.INK, fontsize=18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False, labelcolor=P.INK_2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    P.save(fig, out_path, layout=False)


def plot_followups(lift, out_path):
    """Overall pooled and cross-sectional AUC gain for the follow-up experiments."""
    from bhsl import plotting as P
    import matplotlib.pyplot as plt

    order = ["International", "International (with interactions)", "International (10 markets)",
             "Beta interactions", "Per-regime models"]
    labels = {"International": "+ International\n(original, vs own + US)",
              "International (with interactions)": "+ International\nwith beta interactions",
              "International (10 markets)": "+ 10 international\nmarkets (vs own + US)",
              "Beta interactions": "+ Beta interactions\n(vs own + US + intl)",
              "Per-regime models": "One model per vol\nregime (vs one model)"}
    sub = lift[(lift["slice_type"] == "overall") & lift["comparison"].isin(order)]
    if sub.empty:
        return
    order = [c for c in order if c in set(sub["comparison"])]
    y = np.arange(len(order))
    height = 0.36
    fig, axes = plt.subplots(1, 2, figsize=P.SLIDE_SIZE, sharey=True)
    for ax, metric, title in zip(axes, ["delta_auc", "delta_cs_auc"],
                                 ["Pooled AUC", "Same-day ranking AUC"]):
        for i, model in enumerate(MODELS):
            m = sub[sub["model"] == model].set_index("comparison").reindex(order)
            vals = m[metric].to_numpy()
            err = np.vstack([vals - m[f"{metric}_lo"], m[f"{metric}_hi"] - vals])
            pos = y + (i - 0.5) * height
            ax.barh(pos, vals, height - 0.04, color=P.MODEL_COLORS[model],
                    label=P.MODEL_LABELS[model])
            ax.errorbar(vals, pos, xerr=err, fmt="none", ecolor=P.INK_2, elinewidth=1.2, capsize=4)
        ax.axvline(0, color=P.INK_2, linewidth=1)
        P.style_axes(ax, title, xlabel="Δ (95% CI)", grid_axis="x")
        ax.title.set_fontsize(15)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(y, [labels[c] for c in order], fontsize=12)
    axes[0].invert_yaxis()
    fig.suptitle("Follow-up experiments: none rescues the international signal", x=0.02,
                 ha="left", color=P.INK, fontsize=18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False, labelcolor=P.INK_2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    P.save(fig, out_path, layout=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boot", type=int, default=1000, help="date-bootstrap resamples")
    args = parser.parse_args()

    preds = load_predictions(RESULT_DIRS)
    missing = [fs for fs in RESULT_DIRS if fs not in preds]
    if missing:
        print(f"Skipping result sets that haven't been run yet: {', '.join(missing)}")

    out_dir = config.RESULTS_DIR / "comparison"
    fig_dir = config.RESULTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    lift = lift_table(preds, args.n_boot)
    lift.to_csv(out_dir / "lift.csv", index=False)
    rd = regime_difference_table(preds, args.n_boot)
    rd.to_csv(out_dir / "regime_difference.csv", index=False)
    vsm = vs_majority_table(preds, args.n_boot)
    vsm.to_csv(out_dir / "vs_majority.csv", index=False)
    cal = calibration_table(preds, "own_us_intl")
    cal.to_csv(out_dir / "calibration.csv", index=False)

    main_sets = [fs for fs in ("own", "own_us", "own_us_intl", "all") if fs in preds]
    by_year = pd.concat([pd.read_csv(config.RESULTS_DIR / fs / "metrics_by_year.csv") for fs in main_sets],
                        ignore_index=True)
    shares = importance_share_by_year("all")
    if not shares.empty:
        shares.to_csv(out_dir / "importance_share_by_year.csv", index=False)

    plot_headline(lift, fig_dir / "headline_lift.png")
    plot_lift_by_slice(lift, "International", "delta_auc", fig_dir / "intl_lift_auc_by_regime.png")
    plot_lift_by_slice(lift, "US + International", "delta_auc", fig_dir / "global_lift_auc_by_regime.png")
    plot_lift_by_slice(lift, "International", "delta_cs_auc", fig_dir / "intl_lift_cs_auc_by_regime.png")
    plot_lift_by_slice(lift, "US market", "delta_auc", fig_dir / "us_lift_auc_by_regime.png")
    plot_lift_by_slice(lift, "International (with interactions)", "delta_cs_auc",
                       fig_dir / "intl_x_lift_cs_auc_by_regime.png")
    plot_regime_difference(rd, fig_dir / "regime_difference.png")
    plot_followups(lift, fig_dir / "followups_lift.png")
    plot_vs_majority(vsm, "own_us_intl", fig_dir / "accuracy_vs_majority.png")
    plot_calibration(cal, fig_dir / "calibration.png")
    for model in MODELS:
        plot_auc_by_year(by_year, model, fig_dir / f"auc_by_year_{model}.png")
        if not shares.empty:
            plot_importance_share(shares, model, fig_dir / f"importance_share_{model}.png")
        plot_top_features("all", model, fig_dir / f"top_features_{model}.png")

    pd.set_option("display.width", 160)
    cols = ["comparison", "model", "slice", "base_auc", "new_auc", "delta_auc", "delta_auc_lo",
            "delta_auc_hi", "p_auc_no_better", "q_auc", "delta_cs_auc", "delta_cs_auc_lo",
            "delta_cs_auc_hi", "delta_brier"]
    shown = lift[lift["slice_type"].isin(["overall", "volatility", "trend"])]
    print(shown[cols].to_string(index=False, float_format="%.4f"))
    print("\nRegime differences in Δ AUC:")
    print(rd.drop(columns="n_dates").to_string(index=False, float_format="%.4f"))
    print("\nAccuracy vs majority:")
    vcols = ["feature_set", "model", "slice", "majority_accuracy", "accuracy", "delta_accuracy",
             "delta_accuracy_lo", "delta_accuracy_hi", "q_acc", "share_predicted_outperform"]
    print(vsm[vcols].to_string(index=False, float_format="%.4f"))
    print("\nCalibration (ECE):", cal.groupby("model")["ece"].first().round(4).to_dict())
    print(f"\nWrote {out_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
