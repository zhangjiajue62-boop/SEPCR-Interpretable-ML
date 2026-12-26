"""Raw-margin TreeSHAP, importance shares and first-order ALE."""

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler

from efficiency import FEATURES
from models import SEED

FOCUS = ["A1", "A4", "B3", "B4", "C5", "C4", "D7", "D2", "E3", "E5"]


def contributions(model, test):
    x = model[0].transform(test[FEATURES])
    booster = model[-1].get_booster()
    terms = booster.predict(xgb.DMatrix(x, nthread=1), pred_contribs=True, strict_shape=True).astype(
        float
    )
    if terms.shape != (len(test), 5, len(FEATURES) + 1):
        raise ValueError("Unexpected multiclass TreeSHAP dimensions.")
    margin = model[-1].predict(x, output_margin=True)
    np.testing.assert_allclose(terms.sum(axis=2), margin, atol=2e-4, rtol=0)
    return terms[:, :, :-1]  # Exclude the bias contribution.


def importance(shap):
    magnitude = pd.Series(np.abs(shap).mean(axis=(0, 1)), index=FEATURES)
    if not np.isfinite(magnitude).all() or magnitude.sum() <= 0:
        raise ValueError("No finite SHAP importance to normalize.")
    table = magnitude.to_frame("mean_abs")
    table["share_pct"] = 100 * magnitude / magnitude.sum()
    table["rank"] = magnitude.rank(ascending=False, method="min").astype(int)
    return table.rename_axis("feature").sort_values("rank", kind="stable")


def profiles(model, test, shap, out):
    """Predictor deciles for held-out explanations only. Keep the five margins signed."""
    signed = shap.mean(axis=1)
    points = test[["id", "year", "level", *FEATURES]].copy()
    points[[f"shap_{f}" for f in FEATURES]] = signed
    points.to_csv(out / "shap_points.csv", index=False)
    x = test[FEATURES].astype(float)
    tables = []

    def margin(column, values):
        z = model[0].transform(x.assign(**{column: values}))
        return model[-1].predict(z, output_margin=True).astype(float).mean(axis=1)

    for feature in FOCUS:
        v = x[feature].to_numpy()
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        if len(edges) < 2:
            raise ValueError(f"No variation in {feature} on the test set.")
        bins = np.searchsorted(edges[1:-1], v, side="left")
        count = np.bincount(bins, minlength=len(edges) - 1)
        # Merge empty predictor bins without splitting equal values.
        if (count == 0).any():
            edges = np.delete(edges, np.flatnonzero(count == 0) + 1)
            bins = np.searchsorted(edges[1:-1], v, side="left")
            count = np.bincount(bins, minlength=len(edges) - 1)

        diff = margin(feature, edges[bins + 1]) - margin(feature, edges[bins])
        local = np.bincount(bins, weights=diff) / count
        accum = np.r_[0.0, local.cumsum()]
        ale = (accum[:-1] + accum[1:]) / 2
        ale -= np.average(ale, weights=count)
        avg = np.bincount(bins, weights=signed[:, FEATURES.index(feature)]) / count
        rho = spearmanr(ale, avg).statistic if np.ptp(ale) and np.ptp(avg) else np.nan
        tables.append(
            pd.DataFrame(
                dict(
                    feature=feature,
                    lower=edges[:-1],
                    upper=edges[1:],
                    n=count,
                    ale=ale,
                    shap=avg,
                    spearman=rho,
                )
            )
        )
    curves = pd.concat(tables, ignore_index=True)
    curves.drop(columns="spearman").to_csv(out / "shap_ale.csv", index=False)
    correlations = curves[["feature", "spearman"]].drop_duplicates("feature")
    correlations.to_csv(out / "ale_correlations.csv", index=False)
    correlations.spearman.agg(["count", "median"]).to_csv(out / "ale_summary.csv", header=["rho"])


def group_importance(train, test, labels, params, out, name):
    """Refit within each region or CART leaf, preserving the national row split."""
    tables, status, display = [], [], []
    for group in sorted(labels.unique()):
        a = train.loc[labels.loc[train.index].eq(group)]
        b = test.loc[labels.loc[test.index].eq(group)]
        n = len(set(a.id) | set(b.id))
        missing = sorted(set(range(1, 6)) - set(a.level))
        row = dict(group=group, cities=n, train=len(a), test=len(b),
                   missing_train_levels=",".join(map(str, missing)), status="estimated")
        status.append(row)
        if a.level.nunique() < 2 or b.empty:
            row["status"] = "insufficient training variation or no test observations"
            continue

        # Native XGBoost keeps five score columns even if a small group lacks a level.
        scaler = MinMaxScaler().fit(a[FEATURES])
        z = scaler.transform(a[FEATURES])
        sample = xgb.DMatrix(z, label=a.level.to_numpy() - 1, nthread=1)
        config = dict(params, objective="multi:softprob", num_class=5, seed=SEED,
                      subsample=0.8, colsample_bytree=0.8, nthread=1)
        rounds = config.pop("n_estimators")
        booster = xgb.train(config, sample, num_boost_round=rounds)
        held = xgb.DMatrix(scaler.transform(b[FEATURES]), nthread=1)
        values = booster.predict(held, pred_contribs=True, strict_shape=True).astype(float)
        np.testing.assert_allclose(
            values.sum(axis=2), booster.predict(held, output_margin=True), atol=2e-4, rtol=0
        )
        terms = values[:, :, :-1]
        if not np.any(terms):
            row["status"] = "zero contributions"
            continue
        if missing:
            row["status"] = "descriptive only, incomplete class coverage"
        table = importance(terms).assign(group=group, cities=n, small_group=n < 15)
        tables.append(table)
        if name == "types":
            shares = table.share_pct.iloc[:19].copy()
            shares.loc["Others"] = table.share_pct.iloc[19:].sum()
            display.append(shares.to_frame().assign(group=group))

    pd.DataFrame(status).to_csv(out / f"{name}_coverage.csv", index=False)
    if tables:
        pd.concat(tables).to_csv(out / f"{name}_importance.csv")
    if display:
        pd.concat(display).to_csv(out / "types_top19.csv", index_label="feature")
