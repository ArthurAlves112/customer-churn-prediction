"""Interactive exploration of churn rates."""

import plotly.graph_objects as go
import streamlit as st

from churn import config, ui

customers = ui.get_customers()
ui.header(
    "Churn patterns",
    "Filter the customer base and compare groups. The data is a single snapshot without dates, "
    "so tenure stands in for time.",
)

with st.container(border=True, key="card-filters"):
    filters = st.columns(4)
    contracts = filters[0].multiselect(
        "Contract", config.CATEGORIES["Contract"], placeholder="All contracts"
    )
    internet = filters[1].multiselect(
        "Internet service", config.CATEGORIES["InternetService"], placeholder="All services"
    )
    segments = filters[2].multiselect(
        "Segment", sorted(customers["Segment"].unique()), placeholder="All segments"
    )
    tenure = filters[3].slider("Tenure (months)", 0, 72, (0, 72))

view = customers[customers["tenure"].between(*tenure)]
for column, chosen in (
    ("Contract", contracts), ("InternetService", internet), ("Segment", segments)
):  # fmt: skip
    if chosen:
        view = view[view[column].isin(chosen)]

if view.empty:
    st.info("No customers match these filters. Try removing one.", icon=":material/filter_alt:")
    st.stop()

overall, rate = customers["Churned"].mean(), view["Churned"].mean()
cards = st.columns(3)
cards[0].metric("Customers selected", f"{len(view):,}", border=True, height="stretch")
cards[1].metric(
    "Churn rate",
    f"{rate:.1%}",
    f"{(rate - overall) * 100:+.1f} points vs everyone" if len(view) < len(customers) else None,
    delta_color="inverse",
    border=True,
    height="stretch",
)
cards[2].metric(
    "Average monthly charge", f"${view['MonthlyCharges'].mean():.2f}", border=True, height="stretch"
)
if len(view) < 50:
    st.warning("Fewer than 50 customers: treat these rates with caution.")

DIMENSIONS = {
    "Contract": "Contract",
    "Internet service": "InternetService",
    "Payment method": "PaymentMethod",
    "Tech support": "TechSupport",
    "Online security": "OnlineSecurity",
    "Paperless billing": "PaperlessBilling",
    "Has partner": "Partner",
    "Has dependents": "Dependents",
    "Segment": "Segment",
}
left, right = st.columns(2)
with left:
    choice = st.selectbox("Compare churn by", list(DIMENSIONS))
    table = ui.rate_table(view, DIMENSIONS[choice]).sort_values("Churn rate (%)")
    ui.chart_card(
        f"Churn rate by {choice.lower()}",
        "Hover for the number of customers in each group.",
        ui.rate_bars(table, DIMENSIONS[choice]),
        table,
        key="dimension",
    )
with right:
    measure = st.selectbox("Compare distribution of", ["Monthly charge", "Tenure"])
    column, unit, width = (
        ("MonthlyCharges", "$", 10) if measure == "Monthly charge" else ("tenure", "", 6)
    )
    fig = go.Figure()
    for name, flag, color in (("Stayed", 0, ui.STAYED), ("Left", 1, ui.CHURNED)):
        fig.add_histogram(
            x=view.loc[view["Churned"] == flag, column],
            name=name,
            marker_color=color,
            histnorm="percent",
            xbins=dict(start=0, end=130, size=width),
            hovertemplate=f"<b>{name}</b><br>%{{x}}<br>%{{y:.1f}}% of group<extra></extra>",
        )
    ui.style(fig, legend=True).update_layout(barmode="group", bargap=0.15, bargroupgap=0.05)
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(showgrid=False, tickprefix=unit)
    ui.chart_card(
        f"{measure}: stayed versus left",
        "Share of each group, so the two are comparable despite different sizes.",
        fig,
        view.groupby("Churned")[column].describe().round(1).reset_index(),
        key="distribution",
    )

grid = view.pivot_table(index="InternetService", columns="Contract", values="Churned",
                        aggfunc=["mean", "size"])  # fmt: skip
rates, sizes = grid["mean"] * 100, grid["size"].fillna(0)
fig = go.Figure(
    go.Heatmap(
        z=rates.to_numpy(),
        x=list(rates.columns),
        y=[name if name != "No" else "No internet" for name in rates.index],
        customdata=sizes.to_numpy(),
        colorscale=ui.SEQUENTIAL,
        zmin=0,
        zmax=60,
        xgap=2,
        ygap=2,
        texttemplate="%{z:.0f}%",
        textfont=dict(color=ui.INK, size=14),
        colorbar=dict(ticksuffix="%", outlinewidth=0, thickness=12),
        hovertemplate="<b>%{y}, %{x}</b><br>Churn rate %{z:.1f}%<br>%{customdata:,} customers"
        "<extra></extra>",
    )
)
ui.style(fig, height=300).update_xaxes(showgrid=False)
fig.update_yaxes(showgrid=False)
ui.chart_card(
    "Where risk factors combine",
    "Churn rate for each pairing of internet service and contract.",
    fig,
    rates.round(1).reset_index(),
)
