"""Shared look and cached data for every dashboard page."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn import config
from churn.data import load_customers, target
from churn.model import ChurnModel, load_model
from churn.segments import assign_segments

# Colours checked for colour-blind separation and contrast against SURFACE.
SURFACE = "#141b2b"
INK, MUTED, GRID = "#eef2f8", "#9aa7bd", "#263247"
STAYED, CHURNED = "#338ced", "#e76624"  # blue and orange, on every page
NEUTRAL = "#4a5870"
TENURE_BANDS = ["0-6", "7-12", "13-24", "25-48", "49-72"]  # months
RISK_COLORS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#dc3c3d"}
RISK_ICONS = {
    "Low": ":material/check_circle:",
    "Medium": ":material/warning:",
    "High": ":material/error:",
}
RISK_BADGES = {"Low": "green", "Medium": "yellow", "High": "red"}
SEQUENTIAL = ["#1b2a45", "#1757ac", "#2370cd", "#338ced"]  # dark enough for white labels


@st.cache_resource(show_spinner="Loading the model...")
def get_model() -> ChurnModel:
    return load_model()


@st.cache_data(show_spinner="Loading customers...")
def get_customers() -> pd.DataFrame:
    """Every customer, with a segment and an honest risk score.

    Scores were saved during training: each customer was scored by a model that had not
    been trained on them.
    """
    customers = load_customers()
    scores = pd.read_csv(config.SCORES_PATH)[[config.ID_COLUMN, "Split", "Probability"]]
    customers = customers.merge(scores, on=config.ID_COLUMN, validate="one_to_one")
    customers["Risk"] = get_model().risk_level(customers["Probability"])
    customers["Segment"] = assign_segments(customers)
    customers["Churned"] = target(customers)
    customers["Tenure band"] = pd.cut(
        customers["tenure"],
        [-1, 6, 12, 24, 48, 72],
        labels=TENURE_BANDS,
    ).astype(str)
    return customers


@st.cache_data
def get_metrics() -> dict:
    return json.loads(config.METRICS_PATH.read_text())


def apply_css() -> None:
    """Small touches the Streamlit theme cannot express: filled cards and less empty space."""
    st.html(
        f"""<style>
        [data-testid="stMetric"], [class*="st-key-card-"] {{ background: {SURFACE}; }}
        [data-testid="stMetricValue"] {{ font-weight: 600; }}
        .stMainBlockContainer {{ padding-top: 3.5rem; max-width: 1280px; }}
        </style>"""
    )


def probability_column() -> dict:
    """Table settings for a probability stored as a percentage from 0 to 100."""
    return st.column_config.ProgressColumn(
        "Churn probability", format="%.0f%%", min_value=0, max_value=100
    )


def header(title: str, subtitle: str) -> None:
    st.title(title, anchor=False)
    st.markdown(f":gray[{subtitle}]")


def risk_badge(risk: str) -> None:
    st.badge(f"{risk} risk", icon=RISK_ICONS[risk], color=RISK_BADGES[risk])


def style(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    """Quiet axes and shared colours for every chart."""
    small_titles = dict(title_font_size=13)
    fig.update_layout(
        template=go.layout.Template(layout=dict(xaxis=small_titles, yaxis=small_titles)),
        height=height,
        margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=13),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title=None),
        hoverlabel=dict(bgcolor="#0b1120", bordercolor=GRID, font_color=INK),
        barcornerradius=4,
        bargap=0.45,
    )
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def chart_card(
    title: str, note: str, fig: go.Figure, table: pd.DataFrame | None = None, key: str = ""
) -> None:
    """A bordered card: title, one-line takeaway, chart and the numbers behind it."""
    key = key or title
    slug = "".join(c if c.isalnum() else "-" for c in key.lower())
    with st.container(border=True, key=f"card-{slug}"):
        with st.container(horizontal=True, wrap=False):
            with st.container(gap=None):
                st.markdown(f"**{title}**")
                st.caption(note)
            if table is not None:
                with st.popover("Data", icon=":material/table:", type="tertiary"):
                    st.dataframe(table, hide_index=True, key=f"table-{key}")
        st.plotly_chart(
            fig, theme=None, key=f"chart-{key}", config={"displayModeBar": False}, alt=title
        )


def rate_table(customers: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers and churn rate (in percent) for each value of a column."""
    table = customers.groupby(column, as_index=False).agg(
        Customers=("Churned", "size"), Rate=("Churned", "mean")
    )
    table["Churn rate (%)"] = (table.pop("Rate") * 100).round(1)
    return table


def rate_bars(table: pd.DataFrame, column: str, horizontal: bool = True) -> go.Figure:
    """Churn-rate bars with the value at the tip and the group size on hover."""
    labels, rates = table[column].astype(str), table["Churn rate (%)"]
    fig = go.Figure(
        go.Bar(
            x=rates if horizontal else labels,
            y=labels if horizontal else rates,
            orientation="h" if horizontal else "v",
            marker_color=CHURNED,
            text=[f"{rate:.0f}%" for rate in rates],
            textposition="outside",
            textfont_color=INK,
            customdata=table["Customers"],
            hovertemplate="<b>%{" + ("y" if horizontal else "x") + "}</b><br>Churn rate %{"
            + ("x" if horizontal else "y")
            + ":.1f}%<br>%{customdata:,} customers<extra></extra>",
            cliponaxis=False,
        )
    )  # fmt: skip
    style(fig)
    value_axis = dict(range=[0, max(rates.max() * 1.18, 5)], ticksuffix="%")
    if horizontal:
        fig.update_xaxes(**value_axis)
        fig.update_yaxes(showgrid=False)
    else:
        fig.update_yaxes(**value_axis)
        fig.update_xaxes(showgrid=False)
    return fig


def risk_bars(counts: pd.Series) -> go.Figure:
    """Number of customers at each risk level."""
    counts = counts.reindex(config.RISK_LEVELS, fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=[f"{level} risk" for level in counts.index],
            y=counts.values,
            marker_color=[RISK_COLORS[level] for level in counts.index],
            text=[f"{value:,}" for value in counts.values],
            textposition="outside",
            textfont_color=INK,
            hovertemplate="<b>%{x}</b><br>%{y:,} customers<extra></extra>",
            cliponaxis=False,
        )
    )
    style(fig)
    fig.update_yaxes(range=[0, max(counts.max() * 1.15, 1)], tickformat=",")
    fig.update_xaxes(showgrid=False)
    return fig


def driver_bars(effects: pd.Series, limit: int = 8) -> go.Figure:
    """What pushes one customer above (orange) or below (blue) the average customer."""
    effects = effects[effects.abs() >= 0.005]
    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(limit)[::-1]
    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=top.index,
            orientation="h",
            marker_color=[CHURNED if value > 0 else STAYED for value in top.values],
            hovertemplate="<b>%{y}</b><br>%{x:+.2f} log-odds<extra></extra>",
        )
    )
    style(fig, height=340)
    fig.update_xaxes(title="Effect (log-odds)", zeroline=True, zerolinecolor=MUTED)
    fig.update_yaxes(showgrid=False)
    return fig
