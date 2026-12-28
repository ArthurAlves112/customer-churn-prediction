"""Score one customer, explain the score and suggest what to do."""

import pandas as pd
import streamlit as st

from churn import config, ui
from churn.data import validate_customers
from churn.reports import customer_report
from churn.retention import retention_ideas

model = ui.get_model()
ui.header(
    "Single customer prediction",
    "Describe a customer. The estimate updates as you type.",
)

NO_ADDONS = {column: "No" for column in config.INTERNET_ADDONS}
EXAMPLES = {
    "New fiber customer": {
        "tenure": 2, "MonthlyCharges": 80.0, "Contract": "Month-to-month",
        "InternetService": "Fiber optic", "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes", "Partner": "No", "Dependents": "No", "SeniorCitizen": 0,
        "PhoneService": "Yes", "MultipleLines": "No", **NO_ADDONS, "StreamingTV": "Yes",
    },
    "Settled DSL customer": {
        "tenure": 30, "MonthlyCharges": 60.0, "Contract": "One year", "InternetService": "DSL",
        "PaymentMethod": "Credit card (automatic)", "PaperlessBilling": "Yes", "Partner": "Yes",
        "Dependents": "No", "SeniorCitizen": 0, "PhoneService": "Yes", "MultipleLines": "No",
        **NO_ADDONS, "OnlineSecurity": "Yes", "TechSupport": "Yes",
    },
    "Loyal phone-only customer": {
        "tenure": 60, "MonthlyCharges": 20.0, "Contract": "Two year", "InternetService": "No",
        "PaymentMethod": "Mailed check", "PaperlessBilling": "No", "Partner": "Yes",
        "Dependents": "Yes", "SeniorCitizen": 0, "PhoneService": "Yes", "MultipleLines": "No",
        **NO_ADDONS,
    },
}  # fmt: skip


def load_example() -> None:
    for name, value in EXAMPLES[st.session_state["example"]].items():
        st.session_state[f"customer-{name}"] = value


if "customer-tenure" not in st.session_state:
    st.session_state["example"] = "New fiber customer"
    load_example()

st.segmented_control(
    "Start from an example", list(EXAMPLES), key="example", on_change=load_example, required=True
)


def choose(label: str, column: str, options: list | None = None, **kwargs):
    options = options or config.CATEGORIES[column]
    return st.selectbox(label, options, key=f"customer-{column}", **kwargs)


form, result = st.columns([1, 1], gap="large")
with form:
    with st.container(border=True, key="card-account"):
        st.markdown("**Account**")
        a, b = st.columns(2)
        with a:
            tenure = st.number_input("Tenure (months)", 0, 120, key="customer-tenure")
            contract = choose("Contract", "Contract")
            paperless = choose("Paperless billing", "PaperlessBilling")
        with b:
            monthly = st.number_input(
                "Monthly charge ($)", 0.0, 500.0, step=5.0, key="customer-MonthlyCharges",
                help="Not used in the estimate, because it adds nothing once the services are "
                "known. It is used to work out the revenue at stake.",
            )  # fmt: skip
            payment = choose("Payment method", "PaymentMethod")
    with st.container(border=True, key="card-services"):
        st.markdown("**Services**")
        a, b = st.columns(2)
        with a:
            phone = choose("Phone service", "PhoneService")
        with b:
            lines = choose("Multiple lines", "MultipleLines", ["No", "Yes"], disabled=phone == "No")
        internet = choose("Internet service", "InternetService")
        offline = internet == "No"
        columns = st.columns(2)
        addons = {}
        for i, column in enumerate(config.INTERNET_ADDONS):
            with columns[i % 2]:
                label = {
                    "DeviceProtection": "Device protection",
                    "TechSupport": "Tech support",
                    "OnlineSecurity": "Online security",
                    "OnlineBackup": "Online backup",
                    "StreamingTV": "Streaming TV",
                    "StreamingMovies": "Streaming movies",
                }
                addons[column] = choose(label[column], column, ["No", "Yes"], disabled=offline)  # fmt: skip
    with st.container(border=True, key="card-household"):
        st.markdown("**Household**")
        a, b, c = st.columns(3)
        with a:
            partner = choose("Partner", "Partner")
        with b:
            dependents = choose("Dependents", "Dependents")
        with c:
            senior = choose(
                "Senior citizen",
                "SeniorCitizen",
                [0, 1],
                format_func=lambda value: ["No", "Yes"][value],
            )

# Disabled add-ons get the only value that is possible without internet or phone.
customer = pd.DataFrame(
    [
        {
            "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone,
            "MultipleLines": "No phone service" if phone == "No" else lines,
            "InternetService": internet,
            **{c: "No internet service" if offline else v for c, v in addons.items()},
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly,
        }
    ]
)  # fmt: skip
customer, problems = validate_customers(customer)

with result:
    if not problems.empty:
        st.error("This customer has values the model cannot use.")
        st.dataframe(problems[["Column", "Problem"]], hide_index=True)
        st.stop()

    if phone == "No" and offline:
        st.warning("No phone and no internet: this customer has nothing to cancel.")

    probability = float(model.predict(customer)[0])
    risk = str(model.risk_level(probability))
    effects = model.explain(customer).iloc[0]
    ideas = retention_ideas(model, customer)
    average = ui.get_metrics()["train_churn_rate"]

    with st.container(border=True, key="card-result"):
        st.metric(
            "Estimated churn probability",
            f"{probability:.0%}",
            f"{(probability - average) * 100:+.0f} points vs average customer",
            delta_color="inverse",
        )
        ui.risk_badge(risk)
        st.progress(probability)
        st.caption(
            f"Expected monthly loss: ${probability * monthly:,.2f}. Customers are flagged from "
            f"{model.threshold:.0%} and rated High from {config.HIGH_RISK_CUTOFF:.0%}."
        )

    ui.chart_card(
        "Why this estimate?",
        "Compared with the average customer. Orange raises risk, blue lowers it.",
        ui.driver_bars(effects),
        effects.sort_values(ascending=False).round(3).rename_axis("Feature")
        .reset_index(name="Effect (log-odds)"),
        key="drivers",
    )  # fmt: skip

    with st.container(border=True, key="card-ideas"):
        st.markdown("**Retention ideas**")
        for idea in ideas:
            effect = (
                f" Estimated risk **{probability:.0%} → {idea.new_probability:.0%}**."
                if idea.new_probability is not None
                else ""
            )
            st.markdown(f"- **{idea.title}.** {idea.detail}{effect}")
        st.caption(
            "Estimates show how similar customers behaved. They do not prove the change would "
            "make this customer stay."
        )

    st.download_button(
        "Download report",
        customer_report(customer, probability, risk, effects, ideas),
        file_name="churn_risk_report.html",
        mime="text/html",
        icon=":material/download:",
        on_click="ignore",
    )
