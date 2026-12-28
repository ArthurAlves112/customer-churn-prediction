"""Does new data still look like the training data, and is the model still accurate?"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn import config, ui
from churn.data import validate_customers
from churn.evaluate import score_predictions
from churn.monitoring import (
    MIN_ROWS,
    SHIFTED,
    STABLE,
    drift_report,
    drift_status,
    population_stability_index,
    simulate_shift,
)

model, metrics = ui.get_model(), ui.get_metrics()
customers = ui.get_customers()
train = customers[customers["Split"] == "train"]
test = customers[customers["Split"] == "test"]

ui.header(
    "Model monitoring",
    "Models go stale when customers change. Compare new data with the training data to see when "
    "it is time to retrain. Checks run on demand; no history is stored.",
)

SOURCES = {
    "Held-out customers": "Real customers kept out of training. Expect no drift.",
    "Simulated shift": "SIMULATED: the same customers re-sampled towards new fiber customers.",
    "Upload a CSV": "Same columns as batch scoring. Add a Churn column (Yes/No) to check accuracy.",
}
source = st.segmented_control(
    "Data to check", list(SOURCES), default="Held-out customers", required=True
)
st.caption(SOURCES[source])

if source == "Upload a CSV":
    upload = st.file_uploader("Recent customers", type="csv")
    if upload is None:
        st.stop()
    try:
        current, problems = validate_customers(pd.read_csv(upload))
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"This file could not be read. {error}", icon=":material/error:")
        st.stop()
    if not problems.empty:
        st.warning(f"{problems['Row'].nunique():,} rows with invalid values were skipped.")
        st.dataframe(problems, hide_index=True)
    if current.empty:
        st.stop()
else:
    current = test if source == "Held-out customers" else simulate_shift(test)

if len(current) < MIN_ROWS:
    st.warning(f"Only {len(current)} customers. Drift scores are unreliable below {MIN_ROWS}.")

probability = pd.Series(model.predict(current), index=current.index)
drift = drift_report(train, current)
score_psi = population_stability_index(train["Probability"], probability)
shifted = int((drift["Status"] == "Shifted").sum())

cards = st.columns(4)
cards[0].metric("Customers checked", f"{len(current):,}", border=True, height="stretch")
cards[1].metric("Inputs shifted", f"{shifted} of {len(drift)}", border=True, height="stretch")
cards[2].metric(
    "Prediction drift", drift_status(score_psi), border=True, height="stretch",
    help=f"PSI of the predicted probabilities: {score_psi:.3f}.",
)  # fmt: skip
cards[3].metric(
    "Average churn probability",
    f"{probability.mean():.0%}",
    f"{(probability.mean() - train['Probability'].mean()) * 100:+.1f} points vs training",
    delta_color="off",
    border=True,
    height="stretch",
)

if shifted or score_psi >= SHIFTED:
    st.error(
        "The new data differs from the training data. Check accuracy on recent outcomes and "
        "consider retraining.",
        icon=":material/error:",
    )
elif (drift["Status"] == "Watch").any() or score_psi >= STABLE:
    st.warning("Some inputs have moved. Keep an eye on them.", icon=":material/warning:")
else:
    st.success("No meaningful drift detected.", icon=":material/check_circle:")

left, right = st.columns(2)
with left:
    top = drift.head(10)[::-1]
    icons = {"Stable": "✓", "Watch": "!", "Shifted": "✕"}
    colors = {"Stable": ui.RISK_COLORS["Low"], "Watch": ui.RISK_COLORS["Medium"],
              "Shifted": ui.RISK_COLORS["High"]}  # fmt: skip
    fig = go.Figure(
        go.Bar(
            x=top["PSI"], y=top["Feature"], orientation="h",
            marker_color=[colors[s] for s in top["Status"]],
            text=[f"{icons[s]} {s}" for s in top["Status"]],
            textposition="outside", textfont_color=ui.INK, cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>PSI %{x:.3f}<extra></extra>",
        )
    )  # fmt: skip
    ui.style(fig, height=380).update_yaxes(showgrid=False)
    fig.update_xaxes(range=[0, max(drift["PSI"].max() * 1.3, 0.3)], title="PSI")
    ui.chart_card(
        "Input drift",
        f"Population Stability Index. Below {STABLE} is stable; {SHIFTED} or more has shifted.",
        fig,
        drift.round(4),
    )
with right:
    fig = go.Figure()
    for name, values, color in (
        ("Training", train["Probability"], ui.STAYED), ("New data", probability, ui.CHURNED)
    ):  # fmt: skip
        fig.add_histogram(
            x=values, name=name, marker_color=color, histnorm="percent",
            xbins=dict(start=0, end=1, size=0.1),
            hovertemplate=f"<b>{name}</b><br>%{{x}}<br>%{{y:.1f}}% of customers<extra></extra>",
        )  # fmt: skip
    ui.style(fig, height=380, legend=True).update_layout(bargap=0.15, bargroupgap=0.05)
    fig.update_xaxes(title="Predicted churn probability", tickformat=".0%", showgrid=False)
    fig.update_yaxes(ticksuffix="%")
    ui.chart_card("Prediction drift", "Share of customers at each predicted risk.", fig)

st.subheader("Accuracy on known outcomes", anchor=False)
known = (
    current[config.TARGET]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
    .dropna()
    if config.TARGET in current
    else pd.Series(dtype=float)
)
if known.empty:
    st.info("Add a Churn column with Yes or No to measure accuracy on this data.")
else:
    now = score_predictions(known.astype(int), probability[known.index], model.threshold)
    expected = metrics["candidates"][metrics["selected"]]["test"]
    names = {"roc_auc": "ROC-AUC", "recall": "Recall", "precision": "Precision", "f1": "F1"}
    for card, (key, label) in zip(st.columns(4), names.items(), strict=True):
        if now[key] is None:
            card.metric(label, "n/a", border=True, help="Needs both leavers and stayers.")
        else:
            change = now[key] - expected[key]
            card.metric(
                label, f"{now[key]:.3f}", f"{change:+.3f} vs test" if abs(change) > 5e-4 else None,
                border=True,
            )  # fmt: skip
