"""How good is the model, how was it chosen, and where does it fall short?"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from churn import config, ui
from churn.evaluate import calibration_table, campaign_value, score_predictions

metrics = ui.get_metrics()
winner = metrics["selected"]
final, original = metrics["candidates"][winner], metrics["original_model"]
test = pd.read_csv(config.SCORES_PATH).query("Split == 'test'")
test = test.merge(ui.get_customers()[["customerID", "Churned"]], on="customerID")
actual, probability = test["Churned"], test["Probability"]

ui.header(
    "Model performance",
    f"Measured on {metrics['test_customers']:,} customers the model never saw in training.",
)

scores = final["test"]
low, high = metrics["test_intervals"]["roc_auc"]
r_low, r_high = metrics["test_intervals"]["recall"]
cards = st.columns(4)
cards[0].metric(
    "ROC-AUC", f"{scores['roc_auc']:.3f}", border=True,
    help=f"Chance of ranking a random leaver above a random stayer. 0.5 is guessing, 1 is "
    f"perfect. 95% interval {low:.3f} to {high:.3f}.",
)  # fmt: skip
cards[1].metric(
    "Recall", f"{scores['recall']:.0%}", border=True,
    help=f"Share of leavers the model catches. 95% interval {r_low:.0%} to {r_high:.0%}.",
)  # fmt: skip
cards[2].metric(
    "Precision", f"{scores['precision']:.0%}", border=True,
    help="Share of flagged customers who really left.",
)  # fmt: skip
cards[3].metric(
    "Accuracy", f"{scores['accuracy']:.0%}", border=True,
    help=f"Always guessing 'stays' already scores {metrics['always_stays_accuracy']:.0%}, so "
    "accuracy says little here.",
)  # fmt: skip

compare, threshold_tab, why, fairness = st.tabs(
    ["Model comparison", "Threshold and value", "What drives churn", "Limits and fairness"]
)

with compare:
    st.markdown(
        f"**{winner} was selected.** The rule, applied to training data only: take the simplest "
        "model whose cross-validated ROC-AUC is within one standard error of the best. "
        "It is also fully explainable and quick to run."
    )
    rows = [
        {
            "Model": name,
            "CV ROC-AUC": f"{r['cv_roc_auc']:.3f} ± {r['cv_standard_error']:.3f}",
            "Threshold": r["threshold"],
            **{k: r["test"][k] for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")},
        }
        for name, r in metrics["candidates"].items()
    ]  # fmt: skip
    if original:
        rows.append(
            {
                "Model": "Original project model",
                "CV ROC-AUC": "not measured",
                "Threshold": 0.5,
                **{k: original["test"][k] for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")},
            }
        )  # fmt: skip
    names = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "accuracy": "Accuracy",
             "precision": "Precision", "recall": "Recall", "f1": "F1"}  # fmt: skip
    st.dataframe(
        pd.DataFrame(rows).rename(columns=names),
        hide_index=True,
        column_config={n: st.column_config.NumberColumn(format="%.3f") for n in names.values()},
    )
    if original:
        # Adding 0.0 turns a rounded "-0.0" into "0.0".
        gain_low, gain_high = (round(v, 3) + 0.0 for v in original["auc_gain_interval"])
        same = original["test_at_new_threshold"]["recall"]
        st.info(
            f"**What really improved?** Recall rose from {original['test']['recall']:.0%} to "
            f"{scores['recall']:.0%}, mostly by lowering the decision threshold from 50% to "
            f"{metrics['threshold']:.0%}: the original model would reach {same:.0%} at that "
            f"threshold too. The gain in ranking skill is small ({original['auc_gain']:+.3f} "
            f"ROC-AUC, 95% interval {gain_low:+.3f} to {gain_high:+.3f})"
            + (", and could be chance." if original["auc_gain_interval"][0] <= 0 else "."),
            icon=":material/info:",
        )
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        lines = [(winner, probability, ui.STAYED)]
        if original:
            lines.insert(0, ("Original model", test["Original model"], ui.CHURNED))
        for name, values, color in lines:
            false_rate, true_rate, _ = roc_curve(actual, values)
            fig.add_scatter(
                x=false_rate, y=true_rate, mode="lines", name=name,
                line=dict(color=color, width=2),
                hovertemplate="Catches %{y:.0%} of leavers<br>Wrongly flags %{x:.0%} of stayers",
            )  # fmt: skip
        fig.add_scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Guessing", hoverinfo="skip",
            line=dict(color=ui.MUTED, width=1.5, dash="6px,4px"),
        )  # fmt: skip
        ui.style(fig, height=360, legend=True)
        fig.update_xaxes(title="Stayers wrongly flagged", tickformat=".0%")
        fig.update_yaxes(title="Leavers caught", tickformat=".0%")
        ui.chart_card("ROC curve", "Closer to the top-left corner is better.", fig)
    with right:
        table = calibration_table(actual, probability)
        fig = go.Figure()
        fig.add_scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Perfect", hoverinfo="skip",
            line=dict(color=ui.MUTED, width=1.5, dash="6px,4px"),
        )  # fmt: skip
        fig.add_scatter(
            x=table["Predicted"], y=table["Actual"], mode="lines+markers", name=winner,
            line=dict(color=ui.STAYED, width=2), marker=dict(size=9),
            customdata=table["Customers"],
            hovertemplate="Predicted %{x:.0%}<br>Actually left %{y:.0%}<br>"
            "%{customdata} customers<extra></extra>",
        )  # fmt: skip
        ui.style(fig, height=360, legend=True)
        fig.update_xaxes(title="Predicted probability", tickformat=".0%")
        fig.update_yaxes(title="Actual churn rate", tickformat=".0%")
        ui.chart_card(
            "Calibration",
            "Near the dashed line means a predicted 30% really is about 30%.",
            fig,
            table.round(3).reset_index(drop=True),
        )

with threshold_tab:
    st.write(
        "The threshold decides who gets flagged. Lower catches more leavers but also contacts "
        "more people who were going to stay."
    )
    threshold = st.slider("Flag customers at or above", 0.05, 0.95, metrics["threshold"], 0.01)
    now = score_predictions(actual, probability, threshold)
    left, right = st.columns([2, 3])
    with left:
        c = now["confusion"]
        fig = go.Figure(
            go.Heatmap(
                z=[[c["tn"], c["fp"]], [c["fn"], c["tp"]]],
                x=["Not flagged", "Flagged"],
                y=["Stayed", "Left"],
                colorscale=[ui.SEQUENTIAL[0], ui.SEQUENTIAL[2]],
                showscale=False,
                xgap=2,
                ygap=2,
                texttemplate="%{z:,}",
                textfont=dict(size=22, color=ui.INK),
                hovertemplate="%{y}, %{x}: %{z:,} customers<extra></extra>",
            )
        )
        ui.style(fig, height=300).update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False, autorange="reversed")
        ui.chart_card(
            "Confusion matrix",
            f"Precision {now['precision']:.0%} · Recall {now['recall']:.0%} · F1 {now['f1']:.2f}",
            fig,
            key="confusion",
        )
    with right:
        st.markdown("**Campaign value calculator**")
        st.caption("The three inputs are placeholders. Replace them with your own numbers.")
        a, b, d = st.columns(3)
        cost = a.number_input("Cost per contact ($)", 0.0, 1000.0, 20.0, 5.0)
        value = b.number_input("Value of a saved customer ($)", 0.0, 10000.0, 500.0, 50.0)
        success = d.slider("Success rate (%)", 0, 100, 25, 5) / 100
        sweep = campaign_value(
            actual, probability, np.arange(0.05, 0.96, 0.01), cost, value, success
        )
        here = campaign_value(actual, probability, [threshold], cost, value, success).iloc[0]
        fig = go.Figure(
            go.Scatter(
                x=sweep["Threshold"], y=sweep["Net value"], mode="lines",
                line=dict(color=ui.STAYED, width=2),
                customdata=sweep[["Contacted", "Churners reached"]],
                hovertemplate="Threshold %{x:.0%}<br>Net value $%{y:,.0f}<br>"
                "%{customdata[0]:,} contacted, %{customdata[1]:,} would have left<extra></extra>",
            )
        )  # fmt: skip
        fig.add_scatter(
            x=[threshold], y=[here["Net value"]], mode="markers+text", hoverinfo="skip",
            marker=dict(color=ui.STAYED, size=12, line=dict(color=ui.SURFACE, width=2)),
            text=[f"${here['Net value']:,.0f}"], textposition="top center", textfont_color=ui.INK,
        )  # fmt: skip
        ui.style(fig, height=250)
        fig.update_xaxes(title="Threshold", tickformat=".0%")
        fig.update_yaxes(title="Net value", tickprefix="$", tickformat=",.0f")
        ui.chart_card(
            "Net value of contacting flagged customers",
            f"For the {len(test):,} test customers, under your assumptions.",
            fig,
            sweep.round(2),
            key="value",
        )

with why:
    left, right = st.columns(2)
    with left:
        importance = pd.DataFrame(metrics["importance"]).head(10)[::-1]
        fig = go.Figure(
            go.Bar(
                x=importance["AUC drop"], y=importance["Feature"], orientation="h",
                marker_color=ui.STAYED,
                hovertemplate="<b>%{y}</b><br>ROC-AUC falls by %{x:.3f}<extra></extra>",
            )
        )  # fmt: skip
        ui.style(fig, height=420).update_yaxes(showgrid=False)
        fig.update_xaxes(title="Loss of ROC-AUC when shuffled")
        ui.chart_card(
            "Feature importance",
            "How much worse the model gets when one input is scrambled. Top 10.",
            fig,
            pd.DataFrame(metrics["importance"]).round(4),
        )
    with right:
        weights = ui.get_model().coefficients()
        weights = weights[weights.abs() > 0.02].sort_values(key=abs).tail(12)
        labels = [
            name.replace("_", ": ").replace("InternetService", "Internet")
            .replace("PaymentMethod", "Payment").replace("LogTenure", "Tenure (log)")
            for name in weights.index
        ]  # fmt: skip
        fig = go.Figure(
            go.Bar(
                x=weights.values, y=labels, orientation="h",
                marker_color=[ui.CHURNED if w > 0 else ui.STAYED for w in weights],
                customdata=np.exp(weights.values),
                hovertemplate="<b>%{y}</b><br>Weight %{x:+.2f}<br>Multiplies odds of leaving by "
                "%{customdata:.2f}<extra></extra>",
            )
        )  # fmt: skip
        ui.style(fig, height=420).update_yaxes(showgrid=False)
        fig.update_xaxes(title="Weight", zeroline=True,
                         zerolinecolor=ui.MUTED)  # fmt: skip
        ui.chart_card(
            "Direction of each effect",
            "The model's largest weights. Orange raises churn risk, blue lowers it.",
            fig,
            pd.DataFrame({"Input": labels, "Weight": weights.values.round(3)})[::-1],
        )
    st.caption(
        "Both charts describe associations in this dataset. Neither shows that changing one "
        "thing would cause a customer to stay."
    )

with fairness:
    st.markdown("**Does it work equally well for different people?**")
    groups = pd.DataFrame(metrics["subgroups"])
    shares = ["Actual churn", "Flagged", "Recall", "Precision"]
    st.dataframe(
        groups.assign(**{column: groups[column] * 100 for column in shares}),
        hide_index=True,
        column_config={column: st.column_config.NumberColumn(format="%.0f%%") for column in shares}
        | {"ROC-AUC": st.column_config.NumberColumn(format="%.3f")},
    )
    by_name = groups.set_index("Group")
    st.write(
        f"Gender is not a model input, and results for men and women are similar. Senior citizens "
        f"are flagged far more often ({by_name.loc['Senior citizens', 'Flagged']:.0%} against "
        f"{by_name.loc['Not senior', 'Flagged']:.0%}). They do churn more, but the model also "
        f"ranks them less accurately. Review this before using scores to decide who gets an offer."
    )
    st.markdown(
        """
**Known limits**
- The data is one public sample from a fictional telecom company. Expect different results elsewhere.
- It is a single snapshot, so the model estimates *whether* a customer leaves, not *when*.
- About half of flagged customers would have stayed. Use the flag to prioritise, not to conclude.
- It has no information on complaints, outages, competitor offers or usage.
"""
    )
