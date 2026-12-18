
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Page Configuration
st.set_page_config(
    page_title="Bank Customer Segmentation",
    page_icon="🏦",
    layout="wide"
)

# Load Results
file_path = "outputs/customer_segments.csv"

st.title("🏦 Bank Customer Segmentation")
st.subheader("AI-Based Customer Behaviour Analysis")

if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose Page",
        ["Dashboard", "Customer Segments", "Customer Analysis", "Model Evaluation"]
    )

    if page == "Dashboard":

        st.header("Project Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Customers", len(df))
        col2.metric("Customer Segments", df["Customer_Segment"].nunique())
        col3.metric("Features", len(df.columns) - 1)

        st.divider()

        st.subheader("Customer Distribution")

        segment_counts = df["Customer_Segment"].value_counts().sort_index()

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

        st.plotly_chart(fig, use_container_width=True)

    elif page == "Customer Segments":

        st.header("Customer Segmentation Results")

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download Customer Results",
            df.to_csv(index=False),
            "customer_segments.csv",
            "text/csv"
        )

    elif page == "Customer Analysis":

        st.header("Customer Behaviour Analysis")

        if "PURCHASES" in df.columns:

            purchase_data = df.groupby(
                "Customer_Segment"
            )["PURCHASES"].mean().reset_index()

            fig = px.bar(
                purchase_data,
                x="Customer_Segment",
                y="PURCHASES",
                color="Customer_Segment",
                title="Average Purchases by Segment"
            )

            st.plotly_chart(fig, use_container_width=True)

        if "BALANCE" in df.columns:

            balance_data = df.groupby(
                "Customer_Segment"
            )["BALANCE"].mean().reset_index()

            fig = px.bar(
                balance_data,
                x="Customer_Segment",
                y="BALANCE",
                color="Customer_Segment",
                title="Average Balance by Segment"
            )

            st.plotly_chart(fig, use_container_width=True)

    elif page == "Model Evaluation":

        st.header("Model Evaluation")

        report_path = "outputs/model_evaluation.txt"

        if os.path.exists(report_path):

            with open(report_path, "r") as file:
                report = file.read()

            st.text(report)

        else:
            st.warning("Evaluation report not found.")

        st.info(
            "Deep Learning: Autoencoder | "
            "Machine Learning: K-Means Clustering"
        )

else:

    st.error(
        "Customer results file not found. "
        "Please check outputs/customer_segments.csv"
    )
