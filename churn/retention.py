"""Retention ideas for one customer, and headline findings for the whole business.

Transparent hand-written rules, not machine learning. The model is only used to re-score a
customer "as if" something changed. That shows how similar customers behave; it does not
prove that making the change would cause the customer to stay.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from churn import config
from churn.model import ChurnModel


@dataclass(frozen=True)
class Idea:
    title: str
    detail: str
    new_probability: float | None = None  # None when the idea cannot be simulated


def retention_ideas(model: ChurnModel, customer: pd.DataFrame) -> list[Idea]:
    """Ideas that fit this customer: simulated ones first, largest estimated effect first."""
    row = customer.iloc[0]
    has_internet = row["InternetService"] != "No"
    options = []
    if row["Contract"] == "Month-to-month":
        options.append(
            ("Offer a one-year contract", "Pair it with a modest loyalty discount.",
             {"Contract": "One year"})
        )  # fmt: skip
    if has_internet and row["TechSupport"] == "No":
        options.append(
            ("Include tech support", "A free trial removes a common frustration.",
             {"TechSupport": "Yes"})
        )  # fmt: skip
    if has_internet and row["OnlineSecurity"] == "No":
        options.append(
            ("Include online security", "Bundle it with the current plan.",
             {"OnlineSecurity": "Yes"})
        )  # fmt: skip
    if row["PaymentMethod"] in ("Electronic check", "Mailed check"):
        options.append(
            ("Move to automatic payment", "A small one-off bill credit is a simple nudge.",
             {"PaymentMethod": "Credit card (automatic)"})
        )  # fmt: skip

    current = float(model.predict(customer)[0])
    ideas = []
    for title, detail, change in options:
        probability = float(model.predict(customer.assign(**change))[0])
        if probability < current:
            ideas.append(Idea(title, detail, probability))
    ideas.sort(key=lambda idea: idea.new_probability)

    if row["tenure"] <= 6:
        ideas.append(
            Idea("Add an onboarding call", "The first six months carry the highest churn risk.")
        )
    if row["InternetService"] == "Fiber optic":
        ideas.append(
            Idea("Check fiber service quality", "Fiber customers leave more often; ask why.")
        )
    if not ideas:
        ideas.append(Idea("Keep in touch", "No obvious risk factor to act on."))
    return ideas


def business_findings(customers: pd.DataFrame) -> list[dict]:
    """Recommendations whose numbers are calculated from the data, never typed in."""
    churned = customers[config.TARGET] == "Yes"

    def rate(mask: pd.Series) -> str:
        return f"{churned[mask].mean():.0%}"

    contract, internet = customers["Contract"], customers["InternetService"]
    monthly, early = contract == "Month-to-month", customers["tenure"] <= 6
    fiber = internet == "Fiber optic"
    unsupported = (customers["TechSupport"] == "No") & (customers["OnlineSecurity"] == "No")
    supported = (customers["TechSupport"] == "Yes") & (customers["OnlineSecurity"] == "Yes")
    return [
        {
            "title": "Win the first six months",
            "finding": f"{rate(early)} of customers with six months' tenure or less left, "
            f"against {rate(~early)} of everyone else.",
            "action": "Give every new customer a structured onboarding plan.",
        },
        {
            "title": "Move people off monthly contracts",
            "finding": f"{rate(monthly)} of month-to-month customers left, against "
            f"{rate(contract == 'Two year')} on two-year contracts.",
            "action": "Test a discount for switching to a one-year contract.",
        },
        {
            "title": "Investigate fiber",
            "finding": f"{rate(fiber)} of fiber customers left, against "
            f"{rate(internet == 'DSL')} on DSL.",
            "action": "Survey fiber customers about price and reliability.",
        },
        {
            "title": "Bundle support and security",
            "finding": f"{rate((internet != 'No') & unsupported)} of internet customers with "
            f"neither add-on left, against {rate(supported)} with both.",
            "action": "Trial a free support and security bundle.",
        },
    ]
