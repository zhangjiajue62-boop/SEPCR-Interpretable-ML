"""Six SEPCR classifiers, grouped model selection and one-vs-rest evaluation."""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from efficiency import FEATURES

SEED = 42
SCORES = [f"score_{k}" for k in range(1, 6)]

# Each row is one joint candidate. GridSearchCV breaks exact ties in this order.
SEARCH = {
    "XGBoost": (
        "n_estimators max_depth learning_rate min_child_weight",
        [(500, 6, 0.1, 2), (100, 3, 0.05, 5), (200, 4, 0.05, 2), (200, 6, 0.1, 5)],
    ),
    "RF": (
        "n_estimators max_depth min_samples_leaf max_features",
        [(500, 30, 3, 0.5), (500, 20, 2, 0.5), (250, 10, 5, "sqrt"), (250, 15, 2, "sqrt")],
    ),
    "DT": (
        "max_depth min_samples_split min_samples_leaf",
        [(20, 5, 2), (5, 10, 5), (10, 10, 5), (15, 5, 3)],
    ),
    "LightGBM": (
        "n_estimators max_depth learning_rate num_leaves min_child_samples subsample_freq",
        [
            (200, 3, 0.1, 31, 20, 0),
            (100, 3, 0.05, 7, 30, 1),
            (200, 5, 0.05, 15, 20, 1),
            (300, 6, 0.05, 31, 30, 1),
        ],
    ),
    "SVM": ("C gamma", [(1.0, "scale"), (0.1, "scale"), (10.0, "scale"), (1.0, 0.1)]),
}
# Table R2-1. Retaining all inputs makes this a linear SVM comparison.
LINEAR_SVM = "Linear SVM (original RFE pipeline)"
MODELS = (*SEARCH, LINEAR_SVM)


def estimator(name):
    args = dict(random_state=SEED, n_jobs=1)
    return {
        "XGBoost": XGBClassifier(
            objective="multi:softprob", subsample=0.8, colsample_bytree=0.8, **args
        ),
        "RF": RandomForestClassifier(min_samples_split=5, **args),
        "DT": DecisionTreeClassifier(random_state=SEED),
        "LightGBM": LGBMClassifier(
            subsample=0.8, colsample_bytree=0.8, verbosity=-1,
            deterministic=True, force_col_wise=True, **args
        ),
        "SVM": SVC(kernel="rbf", random_state=SEED),
        LINEAR_SVM: RFE(
            SVC(kernel="linear", C=1.0, random_state=SEED), n_features_to_select=26, step=1
        ),
    }[name]


def scores(model, x):
    if not np.array_equal(model.classes_, np.arange(5)):
        raise ValueError("The classifier must cover all five Jenks levels.")
    if isinstance(model[-1], (SVC, RFE)):
        return model.decision_function(x)
    return model.predict_proba(x)


def aucs(y, values):
    if not np.array_equal(np.unique(y), np.arange(5)):
        raise ValueError("Five-class macro AUC requires all levels in the evaluation partition.")
    return np.array([roc_auc_score(y == i, values[:, i]) for i in range(5)])


def macro_auc(model, x, y):
    return aucs(y, scores(model, x)).mean()


def fit(train, name="XGBoost", params=None):
    """Tune on three inner city folds or refit with previously selected parameters."""
    x = train[FEATURES]
    y = train["level"].to_numpy() - 1
    if not np.array_equal(np.unique(y), np.arange(5)):
        raise ValueError(f"{name} requires all five levels in training.")
    model = Pipeline([("scale", MinMaxScaler()), ("model", estimator(name))])
    if name == LINEAR_SVM:
        if x.shape[1] != model[-1].n_features_to_select or params is not None:
            raise ValueError("The fixed linear SVM requires the original 26 inputs and no overrides.")
        return model.fit(x, y)
    if params is not None:
        model[-1].set_params(**params)
        return model.fit(x, y)

    keys, rows = SEARCH[name]
    grid = [
        {f"model__{k}": [v] for k, v in zip(keys.split(), row, strict=True)}
        for row in rows
    ]
    cv = GroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(x, groups=train["id"]))
    for k, (a, b) in enumerate(folds, 1):
        if np.unique(y[a]).size != 5 or np.unique(y[b]).size != 5:
            raise ValueError(f"Inner city fold {k} lacks a class in training or validation.")
    search = GridSearchCV(model, grid, cv=folds, scoring=macro_auc, error_score="raise", n_jobs=1)
    return search.fit(x, y).best_estimator_


def settings(model, name):
    """Record the fixed linear SVM or selected search parameters."""
    params = model[-1].get_params()
    if name == LINEAR_SVM:
        return {
            "kernel": params["estimator__kernel"],
            "C": params["estimator__C"],
            "n_features_to_select": params["n_features_to_select"],
            "step": params["step"],
        }
    return {key: params[key] for key in SEARCH[name][0].split()}


def predictions(model, test):
    x = test[list(model.feature_names_in_)]
    out = test[["id", "year", "level"]].copy()
    out["predicted"] = model.predict(x).astype(int) + 1
    out[SCORES] = scores(model, x)
    return out


def metrics(pred):
    y = pred["level"].to_numpy() - 1
    guess = pred["predicted"].to_numpy() - 1
    class_auc = aucs(y, pred[SCORES].to_numpy())
    p, r, f, _ = precision_recall_fscore_support(y, guess, average="weighted", zero_division=0)
    return dict(
        n=len(y),
        accuracy=accuracy_score(y, guess),
        weighted_precision=p,
        weighted_recall=r,
        weighted_f1=f,
        macro_auc=class_auc.mean(),
        **{f"auc_{i}": a for i, a in enumerate(class_auc, 1)},
    )


def city_folds(data, shuffle=True):
    cv = GroupKFold(n_splits=5, shuffle=shuffle, random_state=SEED if shuffle else None)
    for train, test in cv.split(data, groups=data["id"]):
        yield data.iloc[train], data.iloc[test]
