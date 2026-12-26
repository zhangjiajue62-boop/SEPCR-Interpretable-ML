"""Core SEPCR workflow for the 2008–2022 city panel."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from cart import city_types, regions
from efficiency import CANDIDATES, FEATURES, KEY, classify, coordinate, read_panel, supplied_score
from explain import contributions, group_importance, importance, profiles
from models import (
    LINEAR_SVM, MODELS, SCORES, SEED, city_folds, fit, metrics, predictions, settings,
)
from production import measure, read_production

ROOT = Path(__file__).resolve().parent


def holdout(d, test_size=0.30):
    return train_test_split(d, test_size=test_size, random_state=SEED)


def screen(panel, out):
    """Figure 6 is descriptive. The exclusion of D1 is prespecified in Section 3.2."""
    r = panel[CANDIDATES].corr(method="pearson")
    r.to_csv(out / "pearson.csv")
    pairs = r.where(np.triu(np.ones(r.shape, dtype=bool), 1)).stack()
    pairs = pairs[pairs.abs() > 0.80]
    pairs.rename("pearson_r").to_csv(out / "high_correlations.csv", index_label=["first", "second"])
    if not len(pairs) or any("D1" not in pair for pair in pairs.index):
        warnings.warn("The |r| > 0.80 screen differs from the prespecified exclusion of D1. "
                      "Review high_correlations.csv before interpreting results.")


def compare(train, test, out):
    """All six classifiers use the same training and test observations."""
    scores, curves, parameters = [], [], {}
    for name in MODELS:
        model = fit(train, name)
        pred = predictions(model, test)
        scores.append(dict(model=name, **metrics(pred)))
        parameters[name] = {"parameters": settings(model, name)}
        if name == "XGBoost":
            baseline = model
        if name == LINEAR_SVM:
            parameters[name]["features"] = np.array(FEATURES)[model[-1].support_].tolist()
        for level, field in enumerate(SCORES, 1):
            fpr, tpr, _ = roc_curve(pred.level == level, pred[field])
            curves.append(pd.DataFrame(dict(model=name, level=level, fpr=fpr, tpr=tpr)))
    pd.DataFrame(scores).to_csv(out / "models.csv", index=False)
    pd.concat(curves).to_csv(out / "roc.csv", index=False)
    (out / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    return baseline


def validate(data, out):
    """Table 3 and Table D2 A use the same five city folds and arithmetic means."""
    rows, assignments = [], []
    for k, (train, test) in enumerate(city_folds(data), 1):
        model = fit(train)
        assignments.append(predictions(model, test).assign(fold=k))
        rows.append(dict(fold=k, **metrics(assignments[-1])))
    stats = pd.DataFrame(rows).set_index("fold")
    stats.loc["mean"] = stats.mean()
    stats.to_csv(out / "city_cv.csv")
    pd.concat(assignments).to_csv(out / "city_predictions.csv", index=False)


def stages(data, out):
    """Fit separate period models and use identical city assignments across periods."""
    folds = list(city_folds(data, shuffle=False))
    tables = []
    for first, last in [(2008, 2015), (2016, 2022)]:
        terms = []
        for train, test in folds:
            a = train.loc[train.year.between(first, last)]
            b = test.loc[test.year.between(first, last)]
            terms.append(contributions(fit(a), b))
        tables.append(importance(np.concatenate(terms)).assign(period=f"{first}-{last}"))
    pd.concat(tables).to_csv(out / "periods.csv")


def measured_score(production, method, out):
    """Optional frontier reconstruction. Keep the raw efficiency scores for inspection."""
    scores = measure(production, method)
    components = scores.copy()
    if method == "super_sbm":
        # An explicit reconstruction convention for scores above the coupling domain.
        components = scores.div(scores.max().clip(lower=1.0))
    values = coordinate(components.PRE, components.CRE)
    source = production[["year", "city"]].join(scores.add_suffix("_raw")).join(components)
    source.assign(y=values).to_csv(out / f"{method}_efficiency.csv", index=False)
    return values


def robustness(data, train, test, model, base, production, out):
    """Section 3.5 (a)–(e). DDF uses the same rows, settings and cutoffs as the baseline."""
    cases = {
        "a_drop_2022": holdout(data[data.year != 2022]),
        "b_drop_municipalities": holdout(data[~(data.id // 10000).isin([11, 12, 31, 50])]),
        "c_train_80": holdout(data, 0.20),
        "e_2011_2022": holdout(data[data.year >= 2011]),
    }
    if production is not None:
        values = measured_score(production, "ddf", out)
        alt = classify(data, values, out, "ddf")
        cases["d_ddf"] = alt.loc[train.index], alt.loc[test.index]

    tables, summary = [], []
    fields = [f"auc_{j}" for j in range(1, 6)] + ["macro_auc"]
    auc = {"Super-SBM": metrics(predictions(model, test))}
    for case, (a, b) in sorted(cases.items()):
        # Do not change class boundaries to compensate for an absent training level.
        if a.level.nunique() != 5:
            missing = sorted(set(range(1, 6)) - set(a.level))
            warnings.warn(f"{case}: no estimate, training lacks levels {missing}.")
            summary.append(dict(case=case, n_train=len(a), n_test=len(b),
                                status=f"Missing training levels {missing}"))
            if case == "d_ddf":
                auc["DDF"] = dict.fromkeys(fields, np.nan)
            continue
        params = settings(model, "XGBoost") if case == "d_ddf" else None
        fitted = fit(a, params=params)
        table = importance(contributions(fitted, b))
        rho = spearmanr(base["rank"], table.loc[base.index, "rank"]).statistic
        tables.append(table.assign(case=case))
        ranks = {f: int(table.at[f, "rank"]) for f in ["B4", "A1", "E3"]}
        summary.append(dict(case=case, rho=rho, **ranks, n_train=len(a), n_test=len(b),
                            status="Estimated"))
        if case == "d_ddf":
            if b.level.nunique() == 5:
                auc["DDF"] = metrics(predictions(fitted, b))
            else:
                warnings.warn("DDF test set lacks a level. Five-class AUC comparison unavailable.")
                auc["DDF"] = dict.fromkeys(fields, np.nan)
    if tables:
        pd.concat(tables).to_csv(out / "robustness_importance.csv")
    pd.DataFrame(summary).to_csv(out / "table_D1.csv", index=False)
    if "DDF" in auc:
        pd.DataFrame(auc).loc[fields].to_csv(
            out / "table_D2_B.csv", index_label="metric", na_rep="NA"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / "data/source.xlsx")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--cart", type=Path, help="Four structural indicators by city or city-year")
    parser.add_argument("--production", type=Path, help="Production inputs for DDF or Super-SBM")
    parser.add_argument("--rebuild-sbm", action="store_true", help="Use annual Super-SBM and pooled maxima")
    parser.add_argument("--robustness", action="store_true", help="Include Section 3.5 checks")
    args = parser.parse_args()
    if args.rebuild_sbm and not args.production:
        parser.error("--rebuild-sbm requires --production")
    if args.production and not (args.robustness or args.rebuild_sbm):
        parser.error("Use --production with --robustness or --rebuild-sbm")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty --out directory to keep analyses separate.")

    panel = read_panel(args.panel)
    prod = read_production(args.production, panel) if args.production else None
    values = measured_score(prod, "super_sbm", out) if args.rebuild_sbm else supplied_score(panel)
    data = classify(panel, values, out)
    data[["y", *CANDIDATES]].agg(["mean", "std", "min", "max"]).T.to_csv(
        out / "descriptive.csv", index_label="variable"
    )
    screen(data, out)
    train, test = holdout(data)
    data[KEY].assign(split=np.where(data.index.isin(test.index), "test", "train")).to_csv(
        out / "split.csv", index=False
    )
    model = compare(train, test, out)
    validate(data, out)
    terms = contributions(model, test)
    base = importance(terms)
    base.to_csv(out / "importance.csv")
    base.groupby(base.index.str[0]).share_pct.agg(["sum", "mean"]).to_csv(
        out / "dimensions.csv", index_label="dimension"
    )
    profiles(model, test, terms, out)
    stages(data, out)
    if args.robustness:
        robustness(data, train, test, model, base, prod, out)
    params = settings(model, "XGBoost")
    group_importance(train, test, regions(data.id), params, out, "regions")
    if args.cart:
        groups = city_types(args.cart, data.id, out)
        group_importance(train, test, groups, params, out, "types")


if __name__ == "__main__":
    main()
