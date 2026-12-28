"""Loading, cleaning, splitting and validating customer data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn import config


def load_customers(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    """Read the Telco dataset and fix its one data-quality problem.

    TotalCharges is blank for 11 customers. All 11 have tenure 0: they have not been
    billed yet, so the true value is 0. (The original project deleted these rows.)
    """
    df = pd.read_csv(path)
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = total.mask(total.isna() & (df["tenure"] == 0), 0.0)
    if df.isna().any().any():
        raise ValueError(f"Unexpected missing values in {path}")
    return df


def target(df: pd.DataFrame) -> pd.Series:
    """Churn as 1 (left) or 0 (stayed)."""
    return (df[config.TARGET] == "Yes").astype(int)


def split_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test).

    The test set is exactly the one the original project used, so old and new models are
    compared on the same unseen customers. The original dropped the tenure-0 customers
    before splitting; here they join the training set instead.
    """
    billed = df[df["tenure"] > 0]
    train, test = train_test_split(
        billed,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=billed[config.TARGET],
    )
    return pd.concat([train, df[df["tenure"] == 0]]), test


def validate_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split uploaded rows into (valid rows, problems).

    Raises ValueError when the file as a whole is unusable (empty, or missing columns).
    Individual bad rows are reported instead, so one typo does not block a whole file.
    Extra columns are kept untouched.
    """
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if df.columns.duplicated().any():
        repeated = sorted(set(df.columns[df.columns.duplicated()]))
        raise ValueError(f"Duplicate column names: {', '.join(repeated)}")
    missing = [column for column in config.INPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The file has column headings but no customers.")
    df = df.reset_index(drop=True)

    problems: list[dict] = []

    def report(mask: pd.Series, column: str, message: str) -> None:
        # +2 turns a zero-based position into the row number seen in Excel (row 1 = headings).
        problems.extend(
            {"Row": int(i) + 2, "Column": column, "Problem": message} for i in df.index[mask]
        )

    for column, allowed in config.CATEGORIES.items():
        lookup = {value.lower(): value for value in allowed}
        cleaned = df[column].astype("string").str.strip().str.lower().map(lookup)
        report(cleaned.isna(), column, f"Must be one of: {', '.join(allowed)}")
        df[column] = cleaned.astype(object)

    for column, (low, high) in config.NUMERIC_LIMITS.items():
        numbers = pd.to_numeric(df[column], errors="coerce")
        bad = ~numbers.between(low, high)  # also catches missing values
        if column != "MonthlyCharges":
            bad |= numbers % 1 != 0
        kind = "number" if column == "MonthlyCharges" else "whole number"
        report(bad, column, f"Must be a {kind} from {low} to {high}")
        df[column] = numbers

    # Combinations that cannot exist, such as streaming TV without internet.
    no_internet = df["InternetService"] == "No"
    for column in config.INTERNET_ADDONS:
        clash = df[column].notna() & (no_internet != (df[column] == "No internet service"))
        report(clash, column, "Contradicts InternetService")
    no_phone = df["PhoneService"] == "No"
    clash = df["MultipleLines"].notna() & (no_phone != (df["MultipleLines"] == "No phone service"))
    report(clash, "MultipleLines", "Contradicts PhoneService")

    report_df = pd.DataFrame(problems, columns=["Row", "Column", "Problem"])
    valid = df.drop(index=[row - 2 for row in report_df["Row"].unique()])
    valid = valid.astype({"SeniorCitizen": int, "tenure": int, "MonthlyCharges": float})
    return valid, report_df.sort_values("Row", ignore_index=True)
