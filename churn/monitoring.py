"""Data drift checks: does new data still look like the data the model learned from?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config

STABLE, SHIFTED = 0.10, 0.25  # widely used rules of thumb, not statistical tests
MIN_ROWS = 200  # below this, PSI is dominated by random noise


def population_stability_index(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """PSI: 0 means identical distributions; larger means further apart."""
    if pd.api.types.is_numeric_dtype(expected) and expected.nunique() > bins:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf  # catch values outside the training range
        expected, actual = pd.cut(expected, edges), pd.cut(actual, edges)
    before = expected.value_counts(normalize=True)
    after = actual.value_counts(normalize=True)
    categories = before.index.union(after.index)
    # A tiny floor avoids dividing by zero when a category is absent from one side.
    before = before.reindex(categories, fill_value=0).astype(float).clip(lower=1e-4)
    after = after.reindex(categories, fill_value=0).astype(float).clip(lower=1e-4)
    return float(((after - before) * np.log(after / before)).sum())


def drift_status(psi: float) -> str:
    if psi < STABLE:
        return "Stable"
    return "Watch" if psi < SHIFTED else "Shifted"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI for every model input, most-changed first."""
    rows = [
        {"Feature": column, "PSI": population_stability_index(reference[column], current[column])}
        for column in config.INPUT_COLUMNS
    ]
    report = pd.DataFrame(rows).sort_values("PSI", ascending=False, ignore_index=True)
    report["Status"] = report["PSI"].map(drift_status)
    return report


def simulate_shift(customers: pd.DataFrame, rows: int = 1000) -> pd.DataFrame:
    """A demo sample tilted towards new fiber customers on monthly contracts."""
    weight = (
        1.0
        + 3 * (customers["InternetService"] == "Fiber optic")
        + 3 * (customers["Contract"] == "Month-to-month")
        + 3 * (customers["tenure"] <= 12)
    )
    return customers.sample(
        rows, replace=True, weights=weight, random_state=config.RANDOM_STATE, ignore_index=True
    )
