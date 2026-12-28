"""Every path, column list and shared constant lives here, so nothing is hard-coded twice."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_customer_churn.csv"
BASELINE_MODEL_PATH = ROOT / "churn_model.pkl"  # the project's original model
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SCORES_PATH = ROOT / "models" / "customer_scores.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

ID_COLUMN = "customerID"
TARGET = "Churn"

INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Allowed values for every category. The form, the CSV validator and the tests all use this.
_YES_NO = ["No", "Yes"]
_ADDON = ["No", "Yes", "No internet service"]
CATEGORIES: dict[str, list[str]] = {
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{column: _ADDON for column in INTERNET_ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# (minimum, maximum) accepted for each number. Wider than the training data on purpose:
# anything outside is almost certainly a typo.
NUMERIC_LIMITS: dict[str, tuple[float, float]] = {
    "SeniorCitizen": (0, 1),
    "tenure": (0, 120),
    "MonthlyCharges": (0, 500),
}

# What a customer row must contain. "gender" and "TotalCharges" are not needed.
INPUT_COLUMNS = [
    "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", *INTERNET_ADDONS, "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges",
]  # fmt: skip

# At or above this probability a flagged customer is "High" rather than "Medium" risk.
# The Low/Medium boundary is the model's decision threshold, chosen during training.
HIGH_RISK_CUTOFF = 0.60
RISK_LEVELS = ["Low", "Medium", "High"]
