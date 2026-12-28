"""Customer segmentation with K-Means, using behaviour only (never the churn outcome)."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from churn import config

SEGMENT_COUNT = 4
SEGMENT_PLAYS = {
    "New, high spend": "Highest priority. Call within the first month, fix service problems "
    "early, and offer support or security add-ons with a one-year contract.",
    "New, low spend": "Build the habit. Send onboarding tips, set up automatic payment and "
    "suggest a contract once the first bills have gone well.",
    "Loyal, high spend": "Protect the revenue. Offer renewal rewards before contracts end and "
    "give priority support.",
    "Loyal, low spend": "Leave well alone. Churn is rare here, so avoid costly campaigns.",
}


def _behaviour(customers: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure": customers["tenure"],
            "charges": customers["MonthlyCharges"],
            "addons": (customers[config.INTERNET_ADDONS] == "Yes").sum(axis=1),
        }
    )


def assign_segments(customers: pd.DataFrame) -> pd.Series:
    """Group customers by tenure, monthly charges and number of internet add-ons."""
    behaviour = _behaviour(customers)
    scaled = StandardScaler().fit_transform(behaviour)
    labels = KMeans(SEGMENT_COUNT, n_init=10, random_state=config.RANDOM_STATE).fit_predict(scaled)
    # K-Means only returns numbers, so name each group after how its average compares.
    centres, overall = behaviour.groupby(labels).mean(), behaviour.mean()
    names = {
        label: ("Loyal" if row["tenure"] > overall["tenure"] else "New")
        + (", high spend" if row["charges"] > overall["charges"] else ", low spend")
        for label, row in centres.iterrows()
    }
    if len(set(names.values())) != SEGMENT_COUNT:
        raise ValueError("Segments no longer map to distinct names; review SEGMENT_COUNT.")
    return pd.Series(labels, index=customers.index).map(names)


def compare_segment_counts(customers: pd.DataFrame) -> pd.DataFrame:
    """Silhouette score (higher = better separated groups) for 2 to 7 segments."""
    scaled = StandardScaler().fit_transform(_behaviour(customers))
    rows = []
    for count in range(2, 8):
        labels = KMeans(count, n_init=5, random_state=config.RANDOM_STATE).fit_predict(scaled)
        score = silhouette_score(scaled, labels, sample_size=2000, random_state=0)
        rows.append({"Segments": count, "Silhouette": round(float(score), 3)})
    return pd.DataFrame(rows)
