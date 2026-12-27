
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# -------------------------
# PAGE CONFIGURATION
# -------------------------

st.set_page_config(
    page_title="ChurnAI | Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

# -------------------------
# LOAD DATA AND MODEL
# -------------------------

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("telco_customer_churn.csv")
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )
    df = df.dropna()
    return df

model = load_model()
df = load_data()

# -------------------------
# CUSTOM DESIGN
# -------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
.metric-card {
    background: #172033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263449;
}
h1, h2, h3 {
    color: #f8fafc;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# SIDEBAR
# -------------------------

st.sidebar.title("📊 ChurnAI")
st.sidebar.caption("Customer Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Churn Analytics",
        "Individual Prediction",
        "Feature Insights"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Model")
st.sidebar.success("Logistic Regression")
st.sidebar.caption("Built with Python + Streamlit")

# -------------------------
# OVERVIEW
# -------------------------

if page == "Overview":

    st.title("Customer Churn Dashboard")
    st.write(
        "Monitor customer retention, explore churn patterns, "
        "and understand customer behavior."
    )

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    retained = (df["Churn"] == "No").sum()
    churn_rate = churned / total_customers * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", f"{churn_rate:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        churn_counts = df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Status", "Customers"]

        fig = px.pie(
            churn_counts,
            names="Status",
            values="Customers",
            hole=0.55,
            title="Churn vs Retained"
        )

        fig.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Monthly Charges Distribution")

        fig = px.histogram(
            df,
            x="MonthlyCharges",
            color="Churn",
            nbins=30,
            title="Monthly Charges by Churn Status"
        )

        fig.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# -------------------------
# CHURN ANALYTICS
# -------------------------

elif page == "Churn Analytics":

    st.title("Churn Analytics")
    st.write("Explore patterns across customer groups.")

    left, right = st.columns(2)

    with left:
        st.subheader("Churn by Contract")

        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group"
        )

        fig.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn by Internet Service")

        internet_data = (
            df.groupby(["InternetService", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            internet_data,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group"
        )

        fig.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tenure vs Monthly Charges")

    fig = px.scatter(
        df,
        x="tenure",
        y="MonthlyCharges",
        color="Churn",
        opacity=0.6
    )

    fig.update_layout(
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        font_color="white"
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------
# INDIVIDUAL PREDICTION
# -------------------------

elif page == "Individual Prediction":

    st.title("Individual Customer Prediction")
    st.write("Enter customer information to estimate churn probability.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple Lines", ["Yes", "No", "No phone service"]
            )
            internet = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )

        with col2:
            protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )
            support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly = st.number_input(
                "Monthly Charges ($)", 0.0, 200.0, 70.0
            )
            total = st.number_input(
                "Total Charges ($)", 0.0, 10000.0, 840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        probability = model.predict_proba(customer)[0][1]
        prediction = model.predict(customer)[0]

        st.divider()
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Estimated Churn Probability",
            f"{probability * 100:.1f}%"
        )

        col2.metric(
            "Model Prediction",
            "Likely to Churn" if prediction == 1 else "Likely to Stay"
        )

        # Customer Risk Segmentation
        if probability >= 0.60:
            risk_level = "HIGH RISK"
            st.error("Customer Risk Level: HIGH RISK")
            st.write("This customer has an elevated estimated likelihood of churn.")

        elif probability >= 0.30:
            risk_level = "MEDIUM RISK"
            st.warning("Customer Risk Level: MEDIUM RISK")
            st.write("This customer has a moderate estimated likelihood of churn.")

        else:
            risk_level = "LOW RISK"
            st.success("Customer Risk Level: LOW RISK")
            st.write("This customer has a lower estimated likelihood of churn.")

        st.progress(float(probability))

        if prediction == 1:
            st.warning(
                "The model predicts this customer is more likely to churn."
            )
        else:
            st.success(
                "The model predicts this customer is more likely to stay."
            )

        st.caption(
            "This is a statistical estimate based on historical data, "
            "not a guarantee of future customer behavior."
        )
# -------------------------
# -------------------------
# FEATURE INSIGHTS
# -------------------------

elif page == "Feature Insights":

    st.title("Feature Importance")
    st.write(
        "Explore which customer characteristics have the strongest "
        "influence on the Logistic Regression model."
    )

    # Get trained model coefficients
    trained_model = model.named_steps["model"]
    trained_preprocessor = model.named_steps["preprocessor"]

    feature_names = trained_preprocessor.get_feature_names_out()
    coefficients = trained_model.coef_[0]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients,
        "Importance": abs(coefficients)
    })

    # Display strongest factors
    importance_df = importance_df.sort_values(
        "Importance", ascending=False
    ).head(15)

    fig = px.bar(
        importance_df.sort_values("Coefficient"),
        x="Coefficient",
        y="Feature",
        orientation="h",
        color="Coefficient",
        color_continuous_scale="RdBu_r",
        title="Top 15 Model Features"
    )

    fig.update_layout(
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        font_color="white",
        yaxis_title="Customer Feature",
        xaxis_title="Logistic Regression Coefficient"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("How to Interpret This Chart")

    col1, col2 = st.columns(2)

    with col1:
        st.success(
            "**Positive coefficients** generally increase "
            "the model's predicted likelihood of churn."
        )

    with col2:
        st.info(
            "**Negative coefficients** generally decrease "
            "the model's predicted likelihood of churn."
        )

    st.caption(
        "Coefficients represent model associations, not proof of causation. "
        "Categorical variables are one-hot encoded and numerical variables "
        "are standardized."
    )
