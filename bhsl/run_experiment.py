"""Walk-forward train/evaluate models on one feature set and write results.

    python -m bhsl.run_experiment                          # baseline: own-stock features
    python -m bhsl.run_experiment --feature-set own_us_intl
    python -m bhsl.run_experiment --feature-set own_us_intl --per-regime
    python -m bhsl.run_experiment --feature-set own_us_intl --metrics-only

--metrics-only rewrites the metric CSVs from saved predictions without retraining.

--per-regime trains a separate model for each volatility tercile (training rows are
assigned with the training-period cutoffs) and predicts each test row with the model
for its regime. Results go to results/<feature_set>_per_regime/.

Outputs land in results/<feature_set>/: predictions, metrics overall / by year /
by regime, and feature importances (per test year and averaged over years).
"""

import argparse
import time

import numpy as np
import pandas as pd

from bhsl import config
from bhsl.evaluate import assign_regimes, metrics_by, vol_tercile_cutoffs
from bhsl.features import FEATURE_SETS, add_interactions
from bhsl.models import MODEL_NAMES, feature_importance, make_model
from bhsl.splits import walk_forward_splits


def fit_predict(name, X_train, y_train, X_test, train_groups=None, test_groups=None):
    """Fit one model (or one per group) and return test probabilities and the model(s)."""
    if train_groups is None:
        model = make_model(name).fit(X_train, y_train)
        return model.predict_proba(X_test)[:, 1], [model]
    prob = np.full(len(X_test), np.nan)
    fitted = []
    for group in np.unique(test_groups):
        tr, te = train_groups == group, test_groups == group
        model = make_model(name).fit(X_train[tr], y_train[tr])
        prob[te] = model.predict_proba(X_test[te])[:, 1]
        fitted.append(model)
    return prob, fitted


def run(df, feature_set, models, first_test_year, per_regime=False):
    features = FEATURE_SETS[feature_set]
    X = df[features].to_numpy()
    y = df["label"].to_numpy()

    preds, importances = [], []
    for year, train_idx, test_idx in walk_forward_splits(df["Date"], df["label_end_date"], first_test_year):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        cutoffs = vol_tercile_cutoffs(train)
        regimes = assign_regimes(test, cutoffs)
        groups = {}
        if per_regime:
            groups = {"train_groups": assign_regimes(train, cutoffs)["vol_regime"].to_numpy(),
                      "test_groups": regimes["vol_regime"].to_numpy()}
        for name in models:
            start = time.time()
            prob, fitted = fit_predict(name, X[train_idx], y[train_idx], X[test_idx], **groups)
            preds.append(pd.DataFrame({
                "Date": test["Date"].to_numpy(), "Ticker": test["Ticker"].to_numpy(),
                "test_year": year, "model": name, "feature_set": feature_set,
                "label": test["label"].to_numpy(), "excess_return": test["excess_return"].to_numpy(),
                "prob": prob,
                "vol_regime": regimes["vol_regime"].to_numpy(),
                "trend_regime": regimes["trend_regime"].to_numpy(),
            }))
            imps = [feature_importance(m, features) for m in fitted]
            if imps[0]:
                # Per-regime: average over the regime models.
                imp = {f: float(np.mean([d[f] for d in imps])) for f in features}
                importances.append({"model": name, "test_year": year, **imp})
            print(f"  {year} {name:<9} train={len(train_idx):>7,} test={len(test_idx):>6,} "
                  f"({time.time() - start:.1f}s)")

    return pd.concat(preds, ignore_index=True), pd.DataFrame(importances)


def result_dir(feature_set, per_regime=False):
    return config.RESULTS_DIR / (feature_set + ("_per_regime" if per_regime else ""))


def write_metrics(preds, out_dir):
    """Write overall / by-year / by-regime metric CSVs; return overall and by-regime."""
    overall = metrics_by(preds, [])
    by_year = metrics_by(preds, ["test_year"])
    by_regime = pd.concat([
        metrics_by(preds, ["vol_regime"]).rename(columns={"vol_regime": "regime"}).assign(regime_type="volatility"),
        metrics_by(preds, ["trend_regime"]).rename(columns={"trend_regime": "regime"}).assign(regime_type="trend"),
    ], ignore_index=True)
    overall.to_csv(out_dir / "metrics_overall.csv", index=False)
    by_year.to_csv(out_dir / "metrics_by_year.csv", index=False)
    by_regime.to_csv(out_dir / "metrics_by_regime.csv", index=False)
    return overall, by_regime


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-set", default="own", choices=FEATURE_SETS)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--first-test-year", type=int, default=config.FIRST_TEST_YEAR)
    parser.add_argument("--per-regime", action="store_true",
                        help="train one model per volatility tercile")
    parser.add_argument("--metrics-only", action="store_true",
                        help="recompute metric CSVs from saved predictions, no retraining")
    args = parser.parse_args()

    if args.metrics_only:
        out_dir = result_dir(args.feature_set, args.per_regime)
        write_metrics(pd.read_parquet(out_dir / "predictions.parquet"), out_dir)
        print(f"Rewrote metrics in {out_dir} from saved predictions")
        return

    df = pd.read_parquet(config.DATASET).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    df = add_interactions(df)
    print(f"Feature set '{args.feature_set}' ({len(FEATURE_SETS[args.feature_set])} features), "
          f"{len(df):,} rows{', one model per volatility regime' if args.per_regime else ''}")

    preds, importances = run(df, args.feature_set, args.models, args.first_test_year, args.per_regime)

    out_dir = result_dir(args.feature_set, args.per_regime)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_dir / "predictions.parquet", index=False)
    overall, by_regime = write_metrics(preds, out_dir)
    if not importances.empty:
        importances.to_csv(out_dir / "feature_importance_by_year.csv", index=False)
        importances.groupby("model").mean(numeric_only=True).drop(columns="test_year").T \
            .to_csv(out_dir / "feature_importance.csv")

    cols = ["model", "n", "base_rate", "accuracy", "f1", "auc", "brier"]
    pd.set_option("display.width", 120)
    print(f"\nOverall (pooled over test years {args.first_test_year}+):")
    print(overall[cols].to_string(index=False, float_format="%.4f"))
    print("\nBy regime:")
    print(by_regime[["regime_type", "regime"] + cols].to_string(index=False, float_format="%.4f"))
    print(f"\nWrote results to {out_dir}")


if __name__ == "__main__":
    main()
