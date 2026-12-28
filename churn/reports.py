"""Downloadable reports."""

from __future__ import annotations

from datetime import date
from html import escape

import pandas as pd

from churn.model import ChurnModel
from churn.retention import Idea


def score_customers(model: ChurnModel, customers: pd.DataFrame) -> pd.DataFrame:
    """Add probability, risk level and the main reasons to each customer, riskiest first."""
    probability = model.predict(customers)
    effects = model.explain(customers)
    names = effects.columns.to_numpy()
    # Up to three features that push each customer's risk up the most.
    order = (-effects.to_numpy()).argsort(axis=1)[:, :3]
    values = effects.to_numpy()
    reasons = [
        ", ".join(names[j] for j in columns if values[i, j] > 0.05)
        for i, columns in enumerate(order)
    ]
    scored = customers.assign(
        ChurnProbability=probability.round(4),
        RiskLevel=model.risk_level(probability),
        MainRiskFactors=reasons,
    )
    return scored.sort_values("ChurnProbability", ascending=False)


def to_csv(df: pd.DataFrame) -> bytes:
    """CSV bytes that are safe to open in Excel.

    Uploaded text starting with = + - or @ could run as a spreadsheet formula, so it is
    prefixed with an apostrophe.
    """
    safe = df.copy()
    for column in safe.columns:
        if not pd.api.types.is_numeric_dtype(safe[column]):
            text = safe[column].map(lambda v: "" if pd.isna(v) else str(v))
            risky = text.str.lstrip().str.startswith(("=", "+", "-", "@"))
            safe[column] = text.where(~risky, "'" + text)
    return safe.to_csv(index=False).encode("utf-8")


def customer_report(
    customer: pd.DataFrame, probability: float, risk: str, effects: pd.Series, ideas: list[Idea]
) -> str:
    """A one-page HTML report that opens in any browser and prints cleanly."""

    def table(rows) -> str:
        cells = "".join(
            f"<tr><td>{escape(str(a))}</td><td>{escape(str(b))}</td></tr>" for a, b in rows
        )
        return f"<table>{cells}</table>"

    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(6)
    drivers = [(name, "Raises risk" if value > 0 else "Lowers risk") for name, value in top.items()]
    actions = [
        (
            f"{idea.title}. {idea.detail}",
            "" if idea.new_probability is None else f"Estimated risk {idea.new_probability:.0%}",
        )
        for idea in ideas
    ]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Churn risk report</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 680px; margin: 40px auto;
       padding: 0 16px; color: #191919; }}
table {{ width: 100%; border-collapse: collapse; }}
td {{ padding: 6px 0; border-bottom: 1px solid #e7e7e7; }}
td:last-child {{ text-align: right; }}
.big {{ font-size: 40px; font-weight: 700; margin: 0; }}
small {{ color: #666; }}
</style></head><body>
<h1>Churn risk report</h1><p>{date.today():%d %B %Y}</p>
<p class="big">{probability:.0%}</p><p>Estimated churn probability: <b>{escape(risk)} risk</b></p>
<h2>What drives this estimate</h2>{table(drivers)}
<h2>Retention ideas</h2>{table(actions)}
<h2>Customer details</h2>{table(customer.iloc[0].items())}
<p><small>A statistical estimate from historical data, not a certainty. Estimated effects
describe how similar customers behaved; they do not prove cause and effect.</small></p>
</body></html>"""
