"""Four behavioural customer groups and how to treat each one."""

import plotly.graph_objects as go
import streamlit as st

from churn import ui
from churn.segments import SEGMENT_PLAYS, compare_segment_counts

customers = ui.get_customers()
ui.header(
    "Customer segments",
    "Groups found by K-Means clustering on tenure, monthly charge and number of add-ons. "
    "The algorithm never saw who churned.",
)

for column, (name, play) in zip(st.columns(4), SEGMENT_PLAYS.items(), strict=True):
    group = customers[customers["Segment"] == name]
    with column.container(border=True, height="stretch", key=f"card-{name}"):
        st.metric(name, f"{group['Churned'].mean():.0%} churn")
        st.caption(
            f"{len(group):,} customers · {group['tenure'].mean():.0f} months · "
            f"${group['MonthlyCharges'].mean():.0f}/month on average"
        )
        st.write(play)

left, right = st.columns([3, 2])
with left:
    chosen = st.segmented_control(
        "Highlight a segment", list(SEGMENT_PLAYS), default="New, high spend", required=True
    )
    fig = go.Figure()
    for name, mask, color in (
        ("Other customers", customers["Segment"] != chosen, ui.NEUTRAL),
        (chosen, customers["Segment"] == chosen, ui.STAYED),
    ):
        points = customers[mask]
        # A sample keeps the chart fast and readable; the shape is the same.
        points = points.sample(min(len(points), 900), random_state=0)
        fig.add_scattergl(
            x=points["tenure"],
            y=points["MonthlyCharges"],
            mode="markers",
            name=name,
            marker=dict(color=color, size=8, opacity=0.55),
            hovertemplate="%{x} months<br>$%{y:.2f} a month<extra></extra>",
        )
    ui.style(fig, height=400, legend=True)
    fig.update_xaxes(title="Tenure (months)")
    fig.update_yaxes(title="Monthly charge", tickprefix="$")
    ui.chart_card(
        "Tenure and spend",
        "Each dot is a customer. Random sample of up to 900 per group.",
        fig,
        key="scatter",
    )
with right:
    table = ui.rate_table(customers, "Segment").sort_values("Churn rate (%)")
    revenue = customers.groupby("Segment")["MonthlyCharges"].sum()
    table["Monthly revenue ($)"] = table["Segment"].map(revenue).round(0)
    ui.chart_card(
        "Churn rate by segment",
        "Early high spenders leave far more often than anyone else.",
        ui.rate_bars(table, "Segment"),
        table,
    )
    with st.expander("Why four segments?"):
        st.write(
            "A silhouette score measures how cleanly groups separate. Two groups scores highest, "
            "but four is almost as good and far more useful for planning campaigns. Names describe "
            "each group's average, so a few customers near a border fit their name loosely."
        )
        scores = st.cache_data(compare_segment_counts, show_spinner="Comparing...")(customers)
        st.dataframe(scores, hide_index=True)
