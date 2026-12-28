"""Feature engineering and preprocessing, bundled so training and the app cannot disagree."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn import config

# Left out on purpose. None of these measurably changed cross-validated ROC-AUC:
#   TotalCharges - almost exactly tenure x MonthlyCharges (correlation 0.9996).
#   gender       - no signal, and best not used for decisions about people anyway.
#   tenure       - replaced by its logarithm (below).
# MonthlyCharges is nearly determined by which services a customer has, which gave it a
# misleading negative weight in Logistic Regression. Only the tree models receive it.
NUMERIC_FEATURES = ["LogTenure"]
TREE_NUMERIC_FEATURES = ["LogTenure", "MonthlyCharges"]
CATEGORICAL_FEATURES = [*config.CATEGORIES, "SeniorCitizen"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw customer rows into model features. Uses no statistics, so it cannot leak."""
    out = df[config.INPUT_COLUMNS].copy()
    # "No internet service" repeats what InternetService already says, so fold it into "No".
    addons = [*config.INTERNET_ADDONS, "MultipleLines"]
    out[addons] = out[addons].replace({"No internet service": "No", "No phone service": "No"})
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # Going from month 1 to 6 matters far more than from 60 to 65; a logarithm captures that.
    out["LogTenure"] = np.log1p(out["tenure"])
    return out[TREE_NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_pipeline(estimator, numeric_features: list[str] = NUMERIC_FEATURES) -> Pipeline:
    """Raw customer rows in, prediction out. Scaling is learned from training folds only."""
    encode = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [("features", FunctionTransformer(add_features)), ("encode", encode), ("model", estimator)]
    )
