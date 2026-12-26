"""Annual CRS frontiers for PRE and CRE. Super-efficiency scores may exceed one."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

KEY = ["year", "city"]
COMMON = KEY + ["K", "E", "L", "GDP"]
HEADERS = {
    "年份": "year",
    "城市": "city",
    "固定资本存量（万元）": "K",
    "能源消耗总量（万吨标准煤）": "E",
    "从业人员数（万人）": "L",
    "实际GDP（万元）": "GDP",
    "CO2排放量（万吨）": "CO2",
    "PM2.5": "PM25",
}


def read_production(path, panel):
    """Align a combined table or the original two production sheets to the panel."""

    def prepare(frame):
        frame.columns = frame.columns.astype(str).str.strip()
        frame = frame.rename(columns=HEADERS)
        if not frame.columns.is_unique or not set(COMMON).issubset(frame):
            raise ValueError(f"Expected unique production fields including {COMMON}.")
        frame["year"] = pd.to_numeric(frame.year, errors="coerce")
        # The original workbook also has earlier years and a final totals row.
        frame = frame.loc[frame.year.isin(panel.year.unique())].copy()
        frame["city"] = frame.city.astype("string").str.strip()
        if len(frame) != len(panel) or frame.duplicated(KEY).any():
            raise ValueError("Each study year must contain exactly the study cities.")
        return frame

    if Path(path).suffix.lower() == ".csv":
        data = prepare(pd.read_csv(path))
    else:
        with pd.ExcelFile(path) as book:
            data = prepare(book.parse("Sheet1" if "Sheet1" in book.sheet_names else 0))
            if "PM25" not in data:
                other = prepare(book.parse("Sheet2"))
                data = data[COMMON + ["CO2"]].merge(
                    other[COMMON + ["PM25"]], on=COMMON, validate="one_to_one"
                )
                if len(data) != len(panel):
                    raise ValueError("The two sheets disagree on city, year, inputs or GDP.")

    required = COMMON + ["CO2", "PM25"]
    result = panel[KEY].copy()
    result["city"] = result.city.astype("string").str.strip()
    result = result.join(data[required].set_index(KEY), on=KEY, validate="one_to_one")
    if result[required].isna().any().any():
        raise ValueError("Incomplete production inputs or unmatched city-year keys.")
    return result


def _solve(cost, eq, rhs, ub=None, cap=None):
    result = linprog(
        cost,
        A_eq=eq,
        b_eq=rhs,
        A_ub=ub,
        b_ub=cap,
        bounds=(0, None),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    x = result.x
    if (
        not np.isfinite(x).all()
        or x.min() < -1e-7
        or np.max(np.abs(eq @ x - rhs)) > 1e-7
        or (ub is not None and np.max(ub @ x - cap) > 1e-7)
    ):
        raise ArithmeticError("Invalid frontier solution.")
    return result


def _ddf(ratios):
    """Maximize beta with GDP expansion and equal proportional pollution contraction."""
    signs = np.array([1.0, 1.0, 1.0, -1.0])
    constraints = np.c_[ratios[:4] * signs[:, None], [0, 0, 0, 1]]
    pollution = np.r_[ratios[4], 1.0][None, :]
    cost = np.r_[np.zeros(ratios.shape[1]), -1.0]
    beta = _solve(cost, pollution, [1.0], constraints, signs).x[-1]
    if not -1e-9 <= beta <= 1 + 1e-9:
        raise ArithmeticError("Invalid directional distance.")
    return 1.0 - np.clip(beta, 0.0, 1.0)


def _sbm(ratios, exclude=False):
    """Non-oriented CRS SBM with one good and one undesirable output.

    Charnes-Cooper variables are the peer weights, five relative slacks and
    a scale factor. The super-efficiency LP uses the exclusion constraints
    in Jiao et al. (2022), Eq. (3). No convexity constraint is imposed.
    """
    n = ratios.shape[1]
    direction = -1.0 if exclude else 1.0
    cost = np.r_[np.zeros(n), np.full(3, -direction / 3), 0, 0, 1]
    norm = np.r_[np.zeros(n + 3), direction / 2, direction / 2, 1]
    signs = np.array([1, 1, 1, -1, 1])
    constraints = np.c_[signs[:, None] * ratios, direction * np.eye(5), -signs]
    if exclude:
        fit = _solve(cost, norm[None, :], [1.0], constraints, np.zeros(5))
    else:
        fit = _solve(cost, np.vstack((constraints, norm)), np.r_[np.zeros(5), 1.0])
    if fit.x[-1] <= 0 or fit.fun <= 0 or direction * (fit.fun - 1.0) > 1e-7:
        raise ArithmeticError("Invalid SBM score or scaling factor.")
    # Verify the original fractional objective in the unscaled variables.
    slacks = fit.x[n:n + 5] / fit.x[-1]
    denom = 1.0 + direction * slacks[3:].mean()
    numerator = 1.0 - direction * slacks[:3].mean()
    if denom <= 0 or not np.isclose(fit.fun, numerator / denom, rtol=1e-7, atol=1e-8):
        raise ArithmeticError("SBM fractional and linearized objectives disagree.")
    return fit.fun


def measure(production, method="super_sbm"):
    """Estimate PRE from annual mean PM2.5 and CRE from annual CO2 emissions."""
    if method not in {"super_sbm", "ddf"}:
        raise ValueError("Expected super_sbm or ddf.")
    if production[KEY].isna().any().any() or production.duplicated(KEY).any():
        raise ValueError("Expected unique and complete city-year keys.")
    scores = np.empty((len(production), 2))
    for year, pos in production.groupby("year").indices.items():
        for j, bad in enumerate(["PM25", "CO2"]):
            data = production.iloc[pos][["K", "E", "L", "GDP", bad]].to_numpy(float)
            if len(data) < 2 or not np.isfinite(data).all() or (data <= 0).any():
                raise ValueError(f"{year}, {bad}: need two or more cities and strictly positive values.")
            for i, own in enumerate(data):
                ratios = (data / own).T
                if method == "ddf":
                    score = _ddf(ratios)
                else:
                    score = _sbm(ratios)
                    # Re-evaluate efficient units against all other cities in that year.
                    if score >= 1.0 - 1e-8:
                        score = _sbm(np.delete(ratios, i, axis=1), exclude=True)
                scores[pos[i], j] = score
    return pd.DataFrame(scores, index=production.index, columns=["PRE", "CRE"])
