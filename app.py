
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Bank Customer Segmentation",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------
# FILE PATHS
# --------------------------------

file_path = "customer_segments.csv"
report_path = "model_evaluation.txt"

# --------------------------------
# PROJECT TITLE
# --------------------------------

st.title("🏦 Bank Customer Segmentation")
st.subheader("AI-Based Customer Behaviour Analysis")

st.markdown(
    "Customer segmentation using Deep Learning "
    "(Autoencoder) and Machine Learning (K-Means)."
)

# --------------------------------
# LOAD CUSTOMER DATA
# --------------------------------

if os.path.exists(file_path):

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            st.error("Customer dataset is empty.")
            st.stop()

        if "Customer_Segment" not in df.columns:
            st.error(
                "Customer_Segment column is missing "
                "from the CSV file."
            )
            st.stop()

    except Exception as e:
        st.error(f"Error loading customer data: {e}")
        st.stop()

    # --------------------------------
    # SIDEBAR NAVIGATION
    # --------------------------------

    st.sidebar.title("🏦 Navigation")

    page = st.sidebar.radio(
        "Choose Page",
        [
            "Dashboard",
            "Customer Segments",
            "Customer Analysis",
            "Model Evaluation"
        ]
    )

    # =================================
    # PAGE 1: DASHBOARD
    # =================================

    if page == "Dashboard":

        st.header("📊 Project Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Customers",
            f"{len(df):,}"
        )

        col2.metric(
            "Customer Segments",
            df["Customer_Segment"].nunique()
        )

        col3.metric(
            "Number of Features",
            len(df.columns) - 1
        )

        st.divider()

        st.subheader("Customer Distribution")

        segment_counts = (
            df["Customer_Segment"]
            .value_counts()
            .sort_index()
        )

        fig = px.bar(
            x=segment_counts.index.astype(str),
            y=segment_counts.values,
            text=segment_counts.values,
            labels={
                "x": "Customer Segment",
                "y": "Number of Customers"
            },
            title="Customers in Each Segment"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Customer Segment Distribution")

        fig2 = px.pie(
            names=segment_counts.index.astype(str),
            values=segment_counts.values,
            title="Percentage of Customers in Each Segment",
            hole=0.4
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # =================================
    # PAGE 2: CUSTOMER SEGMENTS
    # =================================

    elif page == "Customer Segments":

        st.header("👥 Customer Segmentation Results")

        st.write(
            "Explore the customers grouped into "
            "different behavioural segments."
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.download_button(
            label="⬇️ Download Customer Results",
            data=df.to_csv(index=False),
            file_name="customer_segments.csv",
            mime="text/csv"
        )

    # =================================
    # PAGE 3: CUSTOMER ANALYSIS
    # =================================

    elif page == "Customer Analysis":

        st.header("📈 Customer Behaviour Analysis")

        if "PURCHASES" in df.columns:

            purchase_data = df.copy()

            purchase_data["PURCHASES"] = pd.to_numeric(
                purchase_data["PURCHASES"],
                errors="coerce"
            )

            purchase_data = purchase_data.dropna(
                subset=["PURCHASES"]
            )

            purchase_avg = (
                purchase_data.groupby("Customer_Segment")
                ["PURCHASES"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                purchase_avg,
                x="Customer_Segment",
                y="PURCHASES",
                color="Customer_Segment",
                title="Average Purchases by Customer Segment",
                labels={
                    "PURCHASES": "Average Purchase Amount",
                    "Customer_Segment": "Customer Segment"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.warning("PURCHASES column not found.")

        if "BALANCE" in df.columns:

            balance_data = df.copy()

            balance_data["BALANCE"] = pd.to_numeric(
                balance_data["BALANCE"],
                errors="coerce"
            )

            balance_data = balance_data.dropna(
                subset=["BALANCE"]
            )

            balance_avg = (
                balance_data.groupby("Customer_Segment")
                ["BALANCE"]
                .mean()
                .reset_index()
            )

            fig2 = px.bar(
                balance_avg,
                x="Customer_Segment",
                y="BALANCE",
                color="Customer_Segment",
                title="Average Balance by Customer Segment",
                labels={
                    "BALANCE": "Average Balance",
                    "Customer_Segment": "Customer Segment"
                }
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        else:
            st.warning("BALANCE column not found.")

    # =================================
    # PAGE 4: MODEL EVALUATION
    # =================================

    elif page == "Model Evaluation":

        st.header("🧠 Model Evaluation")

        st.subheader("Deep Learning Model: Autoencoder")

        st.write(
            "The Autoencoder is used for feature extraction "
            "and learning compressed representations "
            "of customer data."
        )

        st.subheader("Machine Learning Model: K-Means")

        st.write(
            "K-Means clustering groups customers based "
            "on similar purchasing and transaction patterns."
        )

        st.divider()

        if os.path.exists(report_path):

            with open(report_path, "r", encoding="utf-8") as file:
                report = file.read()

            st.subheader("📋 Evaluation Report")

            st.text(report)

        else:

            st.warning(
                "Evaluation report not found. "
                "Please check model_evaluation.txt."
            )

        st.info(
            "Combined approach: Autoencoder + K-Means Clustering"
        )

# --------------------------------
# DATASET NOT FOUND
# --------------------------------

else:

    st.error(
        "Customer results file not found. "
        "Please check customer_segments.csv "
        "in the GitHub repository."
    )
