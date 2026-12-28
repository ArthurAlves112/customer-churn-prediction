"""Headline numbers, who to contact first, and what to do about churn."""

import streamlit as st

from churn import ui
from churn.retention import business_findings

customers = ui.get_customers()
active = customers[customers["Churned"] == 0]
lost = customers[customers["Churned"] == 1]
flagged = active[active["Risk"] != "Low"]

ui.header(
    "Customer churn overview",
    "Who is leaving, how much revenue is involved, and which active customers need attention.",
)

cards = st.columns(4)
cards[0].metric("Customers", f"{len(customers):,}", border=True)
cards[1].metric("Churn rate", f"{customers['Churned'].mean():.1%}", border=True)
cards[2].metric(
    "Monthly revenue lost",
    f"${lost['MonthlyCharges'].sum():,.0f}",
    border=True,
    help="Combined monthly charges of the customers who left.",
)
cards[3].metric(
    "Monthly revenue at risk",
    f"${flagged['MonthlyCharges'].sum():,.0f}",
    border=True,
    help=f"Combined monthly charges of {len(flagged):,} active customers rated Medium or High "
    "risk. Not all of them will leave.",
)

left, right = st.columns(2)
with left:
    table = ui.rate_table(customers, "Tenure band").set_index("Tenure band").loc[ui.TENURE_BANDS]
    table = table.reset_index()
    fig = ui.rate_bars(table, "Tenure band", horizontal=False)
    # "category" stops Plotly reading a band such as "7-12" as a date.
    fig.update_xaxes(title="Months as a customer", type="category")
    ui.chart_card(
        "Churn rate by tenure",
        "New customers are the most likely to leave.",
        fig,
        table,
    )
with right:
    counts = active["Risk"].value_counts()
    ui.chart_card(
        "Active customers by risk level",
        "Estimated by the model for customers who have not left.",
        ui.risk_bars(counts),
        counts.rename_axis("Risk").reset_index(name="Customers"),
    )

st.subheader("Recommended actions", anchor=False)
for column, item in zip(st.columns(4), business_findings(customers), strict=True):
    with column.container(border=True, height="stretch", key=f"card-{item['title']}"):
        st.markdown(f"**{item['title']}**")
        st.write(item["finding"])
        st.markdown(f":blue[{item['action']}]")
st.caption(
    "These are patterns in historical data, not proof of cause. Test each action on a small "
    "group before rolling it out."
)

st.subheader("Who to contact first", anchor=False)
st.caption("Active customers ranked by churn probability × monthly charge.")
priority = active.assign(
    Expected=active["Probability"] * active["MonthlyCharges"],
    Probability=active["Probability"] * 100,
)
priority = priority.sort_values("Expected", ascending=False).head(100)
st.dataframe(
    priority[
        ["customerID", "Probability", "Risk", "MonthlyCharges", "Expected", "tenure",
         "Contract", "Segment"]
    ],
    hide_index=True,
    height=360,
    column_config={
        "customerID": "Customer",
        "Probability": ui.probability_column(),
        "MonthlyCharges": st.column_config.NumberColumn("Monthly charge", format="$%.2f"),
        "Expected": st.column_config.NumberColumn("Expected monthly loss", format="$%.2f"),
        "tenure": st.column_config.NumberColumn("Tenure (months)"),
    },
)  # fmt: skip
