
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Logistics Intelligence",
    page_icon="🚚",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    file_path = "data/processed/dataco_cleaned.csv"

    if not os.path.exists(file_path):
        return None

    return pd.read_csv(file_path, encoding="latin1")


df = load_data()

if df is None:
    st.error("Cleaned dataset not found. Please check your data folder.")
    st.stop()

# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("🚚 AI-Powered Logistics & Supply Chain Intelligence")

st.markdown(
    "### Shipment Performance | Delivery Risk | Business Intelligence"
)

st.markdown("---")

# --------------------------------------------------
# CHECK REQUIRED COLUMNS
# --------------------------------------------------

actual_col = "Days for shipping (real)"
scheduled_col = "Days for shipment (scheduled)"
risk_col = "Late_delivery_risk"
shipping_col = "Shipping Mode"
region_col = "Order Region"
status_col = "Delivery Status"
order_col = "Order Id"

# Convert important numerical columns

for col in [actual_col, scheduled_col, risk_col]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Calculate actual delivery delay

if actual_col in df.columns and scheduled_col in df.columns:
    df["Delivery_Delay_Days"] = (
        df[actual_col] - df[scheduled_col]
    )

    df["Actual_Delivery_Result"] = df[
        "Delivery_Delay_Days"
    ].apply(
        lambda x: "Late" if pd.notna(x) and x > 0
        else ("On Time / Early" if pd.notna(x) else "Unknown")
    )

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("Dashboard Filters")

filtered_df = df.copy()

if shipping_col in df.columns:
    shipping_options = ["All"] + sorted(
        df[shipping_col].dropna().astype(str).unique().tolist()
    )

    selected_shipping = st.sidebar.selectbox(
        "Select Shipping Mode",
        shipping_options
    )

    if selected_shipping != "All":
        filtered_df = filtered_df[
            filtered_df[shipping_col].astype(str)
            == selected_shipping
        ]

if region_col in df.columns:
    region_options = ["All"] + sorted(
        df[region_col].dropna().astype(str).unique().tolist()
    )

    selected_region = st.sidebar.selectbox(
        "Select Order Region",
        region_options
    )

    if selected_region != "All":
        filtered_df = filtered_df[
            filtered_df[region_col].astype(str)
            == selected_region
        ]

st.sidebar.markdown("---")
st.sidebar.caption("AI Logistics Intelligence Dashboard")

# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.subheader("📊 Key Performance Indicators")

if order_col in filtered_df.columns:
    total_orders = filtered_df[order_col].nunique()
else:
    total_orders = len(filtered_df)

if risk_col in filtered_df.columns:
    risk_rate = filtered_df[risk_col].mean() * 100
else:
    risk_rate = 0

if actual_col in filtered_df.columns:
    avg_shipping_days = filtered_df[actual_col].mean()
else:
    avg_shipping_days = 0

if "Actual_Delivery_Result" in filtered_df.columns:
    known_results = filtered_df[
        filtered_df["Actual_Delivery_Result"] != "Unknown"
    ]

    if len(known_results) > 0:
        on_time_rate = (
            (known_results["Actual_Delivery_Result"]
             == "On Time / Early").mean() * 100
        )
    else:
        on_time_rate = 0
else:
    on_time_rate = 0

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col2.metric(
    "Late Delivery Risk",
    f"{risk_rate:.2f}%"
)

col3.metric(
    "Average Shipping Days",
    f"{avg_shipping_days:.2f}"
)

col4.metric(
    "On-Time / Early Rate",
    f"{on_time_rate:.2f}%"
)

st.markdown("---")

# --------------------------------------------------
# SHIPPING MODE ANALYSIS
# --------------------------------------------------

st.subheader("🚚 Shipping Mode Analysis")

if shipping_col in filtered_df.columns:

    shipping_counts = (
        filtered_df[shipping_col]
        .value_counts()
        .reset_index()
    )

    shipping_counts.columns = [
        "Shipping Mode",
        "Number of Records"
    ]

    fig = px.bar(
        shipping_counts,
        x="Shipping Mode",
        y="Number of Records",
        color="Shipping Mode",
        title="Distribution of Shipping Modes",
        text_auto=True
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# DELIVERY PERFORMANCE
# --------------------------------------------------

st.subheader("📦 Delivery Performance Analysis")

if "Delivery_Delay_Days" in filtered_df.columns:

    delivery_data = filtered_df.dropna(
        subset=["Delivery_Delay_Days"]
    )

    fig = px.histogram(
        delivery_data,
        x="Delivery_Delay_Days",
        nbins=30,
        color_discrete_sequence=["#2563eb"],
        title="Distribution of Actual Delivery Delay"
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="red",
        annotation_text="Scheduled delivery boundary"
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# ACTUAL VS SCHEDULED DELIVERY
# --------------------------------------------------

st.subheader("⏱️ Actual vs Scheduled Shipping Days")

if actual_col in filtered_df.columns and scheduled_col in filtered_df.columns:

    comparison = filtered_df[
        [actual_col, scheduled_col]
    ].dropna()

    if len(comparison) > 0:

        comparison = comparison.sample(
            min(3000, len(comparison)),
            random_state=42
        )

        fig = px.scatter(
            comparison,
            x=scheduled_col,
            y=actual_col,
            title="Actual vs Scheduled Shipping Days",
            opacity=0.5
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# --------------------------------------------------
# REGIONAL PERFORMANCE
# --------------------------------------------------

st.subheader("🌍 Regional Delivery Analysis")

if region_col in filtered_df.columns:

    if "Actual_Delivery_Result" in filtered_df.columns:

        region_data = filtered_df[
            filtered_df["Actual_Delivery_Result"] != "Unknown"
        ]

        if len(region_data) > 0:

            region_performance = (
                region_data.groupby(region_col)
                ["Actual_Delivery_Result"]
                .apply(
                    lambda x: (x == "Late").mean() * 100
                )
                .reset_index(name="Actual Late Rate")
                .sort_values(
                    "Actual Late Rate",
                    ascending=False
                )
                .head(10)
            )

            fig = px.bar(
                region_performance,
                x="Actual Late Rate",
                y=region_col,
                orientation="h",
                title="Regions with Highest Actual Late Rates",
                color="Actual Late Rate",
                color_continuous_scale="Reds"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# --------------------------------------------------
# DELIVERY STATUS
# --------------------------------------------------

st.subheader("📋 Delivery Status Overview")

if status_col in filtered_df.columns:

    status_counts = (
        filtered_df[status_col]
        .value_counts()
        .reset_index()
    )

    status_counts.columns = [
        "Delivery Status",
        "Number of Records"
    ]

    fig = px.pie(
        status_counts,
        names="Delivery Status",
        values="Number of Records",
        title="Delivery Status Distribution",
        hole=0.4
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# --------------------------------------------------
# BUSINESS RECOMMENDATIONS
# --------------------------------------------------

st.markdown("---")

st.subheader("💡 Logistics Business Recommendations")

if "Actual_Delivery_Result" in filtered_df.columns:

    actual_late_rate = (
        filtered_df["Actual_Delivery_Result"] == "Late"
    ).mean() * 100

    if actual_late_rate > 30:

        st.warning(
            "High actual late-delivery rate detected. "
            "Review delivery schedules, carrier performance "
            "and regional logistics operations."
        )

    else:

        st.success(
            "Actual late-delivery rate is not above 30%. "
            "Continue monitoring delivery performance."
        )

if shipping_col in filtered_df.columns and "Delivery_Delay_Days" in filtered_df.columns:

    shipping_performance = (
        filtered_df.groupby(shipping_col)
        ["Delivery_Delay_Days"]
        .mean()
        .sort_values(ascending=False)
    )

    if len(shipping_performance) > 0:

        worst_mode = shipping_performance.index[0]
        worst_delay = shipping_performance.iloc[0]

        st.info(
            f"Review {worst_mode}: it has the highest "
            f"average delivery delay of {worst_delay:.2f} days "
            "among the selected shipping modes."
        )

if region_col in filtered_df.columns and "Actual_Delivery_Result" in filtered_df.columns:

    region_rates = (
        filtered_df.groupby(region_col)
        ["Actual_Delivery_Result"]
        .apply(lambda x: (x == "Late").mean() * 100)
    )

    if len(region_rates) > 0:

        worst_region = region_rates.idxmax()
        worst_rate = region_rates.max()

        st.info(
            f"Prioritize logistics review in {worst_region}, "
            f"where the observed actual late rate is "
            f"{worst_rate:.2f}%."
        )



# --------------------------------------------------
# AI-POWERED DELIVERY RISK PREDICTION
# --------------------------------------------------

st.markdown("---")

st.header("🤖 AI-Powered Delivery Risk Prediction")

st.write(
    "Enter shipment details below to estimate "
    "the risk of late delivery using the trained ML model."
)

model_path = "models/delivery_delay_model.pkl"

if os.path.exists(model_path):

    @st.cache_resource
    def load_ml_model():
        return joblib.load(model_path)

    model_bundle = load_ml_model()

    trained_model = model_bundle["model"]

    numeric_features = model_bundle["numeric_features"]
    categorical_features = model_bundle["categorical_features"]
    feature_columns = model_bundle["feature_columns"]

    st.success(
        f"Machine Learning Model Loaded: "
        f"{model_bundle['model_name']}"
    )

    # Create a reference dataset for default input values

    prediction_reference = df.copy()

    date_column = "order date (DateOrders)"

    if date_column in prediction_reference.columns:

        order_dates = pd.to_datetime(
            prediction_reference[date_column],
            errors="coerce"
        )

        prediction_reference["Order_Month"] = (
            order_dates.dt.month
        )

        prediction_reference["Order_DayOfWeek"] = (
            order_dates.dt.dayofweek
        )

    # Create user input form

    with st.form("delivery_prediction_form"):

        st.subheader("Enter Shipment Information")

        shipment_input = {}

        st.markdown("#### Numerical Information")

        numeric_columns = st.columns(2)

        for i, feature in enumerate(numeric_features):

            if feature in prediction_reference.columns:

                values = pd.to_numeric(
                    prediction_reference[feature],
                    errors="coerce"
                ).dropna()

                if len(values) > 0:
                    default_value = float(values.median())
                else:
                    default_value = 0.0

            else:
                default_value = 0.0

            with numeric_columns[i % 2]:

                shipment_input[feature] = st.number_input(
                    label=feature,
                    value=default_value,
                    format="%.2f",
                    key=f"prediction_{feature}"
                )

        st.markdown("#### Categorical Information")

        categorical_columns = st.columns(2)

        for i, feature in enumerate(categorical_features):

            if feature in prediction_reference.columns:

                options = (
                    prediction_reference[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                options = sorted(options)

            else:
                options = []

            if not options:
                options = ["Unknown"]

            with categorical_columns[i % 2]:

                shipment_input[feature] = st.selectbox(
                    label=feature,
                    options=options,
                    key=f"prediction_{feature}"
                )

        predict_button = st.form_submit_button(
            "Predict Delivery Risk",
            use_container_width=True
        )

    # Run prediction

    if predict_button:

        input_df = pd.DataFrame(
            [shipment_input],
            columns=feature_columns
        )

        prediction = trained_model.predict(input_df)[0]

        probability = trained_model.predict_proba(
            input_df
        )[0][1]

        st.markdown("---")

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:

                st.error("⚠️ HIGH DELIVERY RISK")

                st.write(
                    "The model predicts that this shipment "
                    "belongs to the late-delivery-risk category."
                )

            else:

                st.success("✅ LOW DELIVERY RISK")

                st.write(
                    "The model predicts that this shipment "
                    "belongs to the lower-risk category."
                )

        with result_col2:

            st.metric(
                "Model Risk Score",
                f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))

        st.info(
            "This score represents the model's estimated "
            "probability for the late-delivery-risk class. "
            "It is not a guarantee of actual delivery performance."
        )

else:

    st.warning(
        "Trained ML model not found. "
        "Please complete Stage 5 model training first."
    )


# --------------------------------------------------
# RAW DATA VIEW
# --------------------------------------------------

st.markdown("---")

with st.expander("View Shipment Dataset"):

    st.dataframe(
        filtered_df.head(500),
        use_container_width=True
    )

    st.caption(
        f"Showing up to 500 of {len(filtered_df):,} filtered records."
    )

st.markdown("---")

st.caption(
    "AI-Powered Logistics & Supply Chain Intelligence | "
    "Data Science Portfolio Project"
)
