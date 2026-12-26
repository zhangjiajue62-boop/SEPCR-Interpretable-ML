"""Study panel, coupling coordination and the single SEPCR classification rule."""

import warnings

import jenkspy
import numpy as np
import pandas as pd

KEY = ["id", "city", "year"]
YEARS = range(2008, 2023)
CANDIDATES = [f"{g}{i}" for g, n in zip("ABCDE", (5, 5, 5, 7, 5)) for i in range(1, n + 1)]
FEATURES = [f for f in CANDIDATES if f != "D1"]  # Prespecified in Section 3.2
JENKS_BREAKS = (0.35, 0.40, 0.44, 0.51)  # Figures 3 and 5, inclusive lower bounds


def read_panel(path):
    """Read processed predictors and continuous measures. Ignore any supplied classes."""
    allowed = set(KEY + CANDIDATES + ["y", "PRE", "CRE"])
    if path.suffix.lower() == ".csv":
        d = pd.read_csv(path, usecols=lambda col: col in allowed)
    else:
        d = pd.read_excel(path, sheet_name="Sheet1", usecols=lambda col: col in allowed)
    missing = set(KEY + CANDIDATES) - set(d)
    if missing:
        raise ValueError(f"Missing panel fields: {sorted(missing)}")
    d["city"] = d.city.astype("string").str.strip()
    numeric = ["id", "year", *CANDIDATES]
    d[numeric] = d[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(d[numeric].to_numpy(float)).all() or d.city.fillna("").eq("").any():
        raise ValueError("Provide complete city keys and finite processed predictors.")
    if (
        len(d) != 274 * len(YEARS)
        or set(d.year) != set(YEARS)
        or d.id.nunique() != 274
        or d.city.nunique() != 274
        or d.duplicated(["id", "year"]).any()
        or d.groupby("id").city.nunique().max() != 1
        or (d.id % 1 != 0).any()
        or not d.id.between(100000, 999999).all()
    ):
        raise ValueError("Expected 274 six-digit city codes, each observed annually in 2008–2022.")
    return d.astype({"id": int, "year": int})


def coordinate(pre, cre):
    """Modified coupling coordination index, using the smaller and larger efficiency."""
    x, z = np.asarray(pre, dtype=float), np.asarray(cre, dtype=float)
    low, high = np.minimum(x, z), np.maximum(x, z)
    if not ((low >= 0) & (high <= 1) & (high > 0)).all():
        raise ValueError("PRE and CRE must lie in [0,1] with a positive maximum in every row.")
    coupling = np.sqrt((1 - (high - low)) * low / high)
    return np.sqrt(coupling * (low + high) / 2)


def supplied_score(panel):
    """Use continuous SEPCR or reconstruct it from bounded efficiencies."""
    if "y" in panel:
        return panel.y.to_numpy(dtype=float)
    if {"PRE", "CRE"}.issubset(panel):
        return coordinate(panel.PRE, panel.CRE)
    raise ValueError("Provide continuous y or both PRE and CRE.")


def jenks_levels(values):
    """Apply the reported breaks to every outcome. The highest interval includes 1."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
        raise ValueError("Expected finite continuous SEPCR in [0,1].")
    return np.searchsorted(JENKS_BREAKS, y, side="right") + 1


def classify(d, values, out, label="baseline"):
    """Save labels and counts using the same fixed scale for baseline and DDF."""
    y = np.asarray(values, dtype=float)
    levels = jenks_levels(y)
    baseline = label == "baseline"
    prefix = "" if baseline else f"{label}_"
    result = d.assign(y=y, level=levels)
    result[KEY + ["y", "level"]].to_csv(out / f"{prefix}levels.csv", index=False)
    counts = np.bincount(levels, minlength=6)[1:]
    bounds = pd.DataFrame({
        "level": range(1, 6),
        "lower_inclusive": (0.0, *JENKS_BREAKS),
        "upper": (*JENKS_BREAKS, 1.0),
        "upper_inclusive": [False] * 4 + [True],
        "count": counts,
    })
    if baseline:
        # Diagnostic only. Compare the observed maxima of the first four groups
        # with an independent full-panel Jenks fit. Never replace the paper's labels.
        if not counts.all():
            raise ValueError(f"Missing baseline SEPCR level. Counts: {counts.tolist()}")
        maxima = [y[levels == k].max() for k in range(1, 5)]
        fitted = jenkspy.jenks_breaks(y, n_classes=5)
        matches = np.array_equal(maxima, fitted[1:-1])
        bounds["matches_full_panel_jenks"] = matches
        if not matches:
            warnings.warn("Paper intervals differ from the empirical Jenks partition. "
                          "The reported cutoffs remain in effect.")
    bounds.to_csv(out / f"{prefix}jenks_breaks.csv", index=False)
    if baseline:
        annual = pd.crosstab(result.year, result.level).reindex(columns=range(1, 6), fill_value=0)
        annual.columns = [f"level_{i}" for i in annual.columns]
        annual["mean_sepcr"] = result.groupby("year").y.mean()
        annual["upper_two_pct"] = 100 * (annual.level_4 + annual.level_5) / result.groupby("year").size()
        annual.to_csv(out / "annual.csv")
    return result
