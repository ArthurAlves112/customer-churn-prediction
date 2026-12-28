"""Score a whole CSV of customers."""

import pandas as pd
import streamlit as st

from churn import config, ui
from churn.data import validate_customers
from churn.reports import score_customers, to_csv

model = ui.get_model()
ui.header(
    "Batch scoring",
    "Upload customers as a CSV file and download each one's risk, with the main reasons. "
    "Files stay in memory and are never saved.",
)

customers = ui.get_customers()
columns = [config.ID_COLUMN, *config.INPUT_COLUMNS]
sample = customers.loc[customers["Split"] == "test", columns].head(200)

with st.container(horizontal=True):
    st.download_button(
        "Download sample file", to_csv(sample), "sample_customers.csv", "text/csv",
        icon=":material/download:", on_click="ignore",
    )  # fmt: skip
    use_sample = st.toggle("Use the sample without uploading")
with st.expander("What must the file contain?"):
    st.write(
        "One row per customer with the columns below. Extra columns, such as a customer ID, "
        "are kept in the results."
    )
    rules = [
        {"Column": c, "Accepted values": ", ".join(v)} for c, v in config.CATEGORIES.items()
    ] + [
        {"Column": c, "Accepted values": f"{low} to {high}"}
        for c, (low, high) in config.NUMERIC_LIMITS.items()
    ]
    st.dataframe(pd.DataFrame(rules), hide_index=True)

upload = st.file_uploader("Customer CSV", type="csv")
if upload is None and not use_sample:
    st.stop()

try:
    raw = pd.read_csv(upload) if upload is not None else sample
    valid, problems = validate_customers(raw)
except (ValueError, UnicodeDecodeError) as error:  # pandas parsing errors are ValueErrors
    st.error(f"This file could not be read. {error}", icon=":material/error:")
    st.stop()

if not problems.empty:
    skipped = problems["Row"].nunique()
    st.warning(f"{skipped:,} of {len(raw):,} rows were skipped because of invalid values.")
    with st.expander("See what to fix", expanded=valid.empty):
        st.dataframe(problems, hide_index=True)
if valid.empty:
    st.stop()

scored = score_customers(model, valid)
flagged = scored[scored["RiskLevel"] != "Low"]
cards = st.columns(4)
cards[0].metric("Customers scored", f"{len(scored):,}", border=True)
cards[1].metric("Flagged at risk", f"{len(flagged):,}", border=True)
cards[2].metric(
    "Average churn probability", f"{scored['ChurnProbability'].mean():.0%}", border=True
)
cards[3].metric("Monthly revenue flagged", f"${flagged['MonthlyCharges'].sum():,.0f}", border=True)

left, right = st.columns([1, 2])
with left:
    ui.chart_card(
        "Risk levels",
        "Customers in this file.",
        ui.risk_bars(scored["RiskLevel"].value_counts()),
        key="batch-risk",
    )
with right:
    levels = st.pills(
        "Show risk levels", config.RISK_LEVELS, selection_mode="multi", default=config.RISK_LEVELS
    )
    table = scored[scored["RiskLevel"].isin(levels)]
    table = table.assign(ChurnProbability=table["ChurnProbability"] * 100)
    front = [c for c in (config.ID_COLUMN,) if c in table]
    front += ["ChurnProbability", "RiskLevel", "MainRiskFactors", "MonthlyCharges"]
    st.dataframe(
        table[front + [c for c in table if c not in front]],
        hide_index=True,
        height=330,
        column_config={
            "customerID": "Customer",
            "ChurnProbability": ui.probability_column(),
            "RiskLevel": "Risk",
            "MainRiskFactors": "Main risk factors",
            "MonthlyCharges": st.column_config.NumberColumn("Monthly charge", format="$%.2f"),
        },
    )
    st.download_button(
        "Download all results", to_csv(scored), "churn_predictions.csv", "text/csv",
        icon=":material/download:", type="primary", on_click="ignore",
    )  # fmt: skip
