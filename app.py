"""ChurnAI dashboard. Run with: streamlit run app.py"""

import streamlit as st

from churn import config
from churn.ui import apply_css, get_metrics

st.set_page_config(
    page_title="ChurnAI | Customer Intelligence",
    page_icon=":material/insights:",
    layout="wide",
)

st.logo(str(config.ROOT / "assets" / "logo.svg"), size="large")
apply_css()

page = st.navigation(
    {
        "Analytics": [
            st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
            st.Page("views/patterns.py", title="Churn patterns", icon=":material/bar_chart:"),
            st.Page("views/segments.py", title="Customer segments", icon=":material/groups:"),
        ],
        "Predictions": [
            st.Page("views/predict.py", title="Single customer", icon=":material/person_search:"),
            st.Page("views/batch.py", title="Batch scoring", icon=":material/upload_file:"),
        ],
        "Model": [
            st.Page("views/performance.py", title="Performance", icon=":material/speed:"),
            st.Page("views/monitoring.py", title="Monitoring", icon=":material/monitor_heart:"),
        ],
    }
)  # fmt: skip

try:
    metrics = get_metrics()
except FileNotFoundError:
    st.error("The model has not been trained yet. Run `python train_model.py`, then reload.")
    st.stop()

with st.sidebar:
    st.caption(
        f"{metrics['selected']} · trained {metrics['trained_at']}  \n"
        f"Test ROC-AUC {metrics['candidates'][metrics['selected']]['test']['roc_auc']:.3f}"
    )

page.run()
