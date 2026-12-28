"""Print a quick data-quality report: python inspect_data.py"""

import pandas as pd

from churn import config
from churn.data import load_customers, target

raw = pd.read_csv(config.DATA_PATH)
clean = load_customers()
churned = target(clean)
blank = pd.to_numeric(raw["TotalCharges"], errors="coerce").isna()

print("DATA QUALITY REPORT")
print("-------------------")
print(f"Rows and columns:       {raw.shape[0]:,} x {raw.shape[1]}")
print(f"Duplicate customer IDs: {raw[config.ID_COLUMN].duplicated().sum()}")
print(
    f"Blank TotalCharges:     {blank.sum()} (all with tenure 0: {(raw.loc[blank, 'tenure'] == 0).all()})"
)
print(f"Missing after cleaning: {clean.isna().sum().sum()}")
print(f"Churned:                {churned.sum():,} ({churned.mean():.1%})")
print("\nChurn rate by contract:")
print(churned.groupby(clean["Contract"]).mean().map("{:.1%}".format).to_string())
