"""The saved model: a fitted pipeline plus everything needed to use and explain it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from churn import config

FEATURE_LABELS = {
    "LogTenure": "Tenure",
    "Contract": "Contract",
    "InternetService": "Internet service",
    "PaymentMethod": "Payment method",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "MultipleLines": "Multiple phone lines",
    "PhoneService": "Phone service",
    "PaperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
}


@dataclass
class ChurnModel:
    pipeline: Pipeline
    threshold: float  # flag a customer at or above this probability
    reference: pd.Series  # average encoded training customer, the baseline for explanations

    @classmethod
    def build(cls, pipeline: Pipeline, threshold: float, train: pd.DataFrame) -> ChurnModel:
        if not hasattr(pipeline[-1], "coef_"):
            raise TypeError(
                "ChurnModel.explain() needs a linear model. Add a suitable explainer "
                "(for example SHAP) before deploying a tree-based winner."
            )
        encoded = pipeline[:-1].transform(train)
        names = pipeline["encode"].get_feature_names_out()
        return cls(pipeline, threshold, pd.Series(encoded.mean(axis=0), index=names))

    def predict(self, customers: pd.DataFrame) -> np.ndarray:
        """Churn probability for each customer."""
        return self.pipeline.predict_proba(customers)[:, 1]

    def risk_level(self, probability) -> np.ndarray:
        """Low: not flagged. Medium: flagged. High: flagged and at or above 60%."""
        probability = np.asarray(probability)
        return np.select(
            [probability >= config.HIGH_RISK_CUTOFF, probability >= self.threshold],
            ["High", "Medium"],
            default="Low",
        )

    def explain(self, customers: pd.DataFrame) -> pd.DataFrame:
        """How much each feature moves each customer away from the average customer.

        For a linear model this is exact, not an approximation: weight x (value - average).
        Units are log-odds; positive raises churn risk. One row per customer, one column
        per original feature, and each row sums to that customer's distance from average.
        These equal SHAP values under SHAP's feature-independence assumption.
        """
        encoded = self.pipeline[:-1].transform(customers)
        effects = (encoded - self.reference.to_numpy()) * self.pipeline[-1].coef_[0]
        # Sum one-hot columns such as "Contract_One year" back into "Contract".
        groups = [FEATURE_LABELS[name.split("_")[0]] for name in self.reference.index]
        table = pd.DataFrame(effects, index=customers.index, columns=self.reference.index)
        return table.T.groupby(groups).sum().T

    def coefficients(self) -> pd.Series:
        return pd.Series(self.pipeline[-1].coef_[0], index=self.reference.index)


def save_model(model: ChurnModel, path: Path = config.MODEL_PATH) -> None:
    joblib.dump(model, path)


def load_model(path: Path = config.MODEL_PATH) -> ChurnModel:
    """Load the trained model. Only ever load model files you created: they can run code."""
    if not Path(path).exists():
        raise FileNotFoundError(f"No model at {path}. Create it with: python train_model.py")
    return joblib.load(path)
