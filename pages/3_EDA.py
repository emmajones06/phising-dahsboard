import streamlit as st
import pandas as pd
import plotly.express as px
from functions.feature_engineering_functions import *

st.session_state["categorical_columns"] = ["sender_email", "reply_to", "receiver_email", "attachment_type", "spf_result", "dkim_result", 
    "sender_tld", "reply_to_tld", "reply_domain_match"]
st.session_state["binary_columns"] = ["has_attachment","has_reply_to", "has_sender_email", "has_sender_email", "subject_has_urgency", 
    "subject_has_threat", "subject_has_reward", "subject_has_authority", "subject_has_action", "subject_has_politeness", "body_has_urgency", 
    "body_has_threat", "body_has_reward", "body_has_authority", "body_has_action", "body_has_politeness", "subject_has_sn",
    "subject_has_rn", "body_has_sn", "body_has_rn", "is_weekend"]
st.session_state["numerical_columns"] = ["num_links", "email_size_kb", "received_hops", "subject_length", "subject_special_chars_pct", "subject_number_pct", "subject_uppercase_pct",
    "subject_word_count", "body_length", "body_special_chars_pct", "body_number_pct"]

def EngineerFeatures(df):
    df = engineer_features(df)
    return df

def DisplayCategoricalResults(engineered_df):
    st.header("Categorical Feature Analysis")
    categorical_columns = st.session_state["categorical_columns"]

    selected_categorical = st.selectbox(
        "Select a categorical feature",
        categorical_columns
    )

    domain_columns = ["sender_email", "reply_to", "receiver_email"]
    if selected_categorical in domain_columns:
        values = engineered_df[selected_categorical].fillna("Missing")
        top_20 = values.value_counts().head(20).index
        filtered_df = engineered_df[values.isin(top_20)]

        chart_data = pd.crosstab(
            filtered_df[selected_categorical],
            filtered_df["label"],
            normalize="columns"
        ) * 100

    else:
        chart_data = pd.crosstab(
            engineered_df[selected_categorical].fillna("Missing"),
            engineered_df["label"],
            normalize="columns"
        ) * 100

    chart_data = chart_data.rename(
        columns={0: "Legitimate", 1: "Phishing"}
    )

    chart_data = chart_data.reset_index().melt(
        id_vars=selected_categorical,
        var_name="Email Classification",
        value_name="Percentage"
    )

    fig = px.bar(
        chart_data,
        x=selected_categorical,
        y="Percentage",
        color="Email Classification",
        barmode="group",
        title=f"{selected_categorical.replace('_', ' ').title()} by Email Classification",
        labels={
            selected_categorical: selected_categorical.replace("_", " ").title(),
            "Percentage": "Percentage of emails (%)"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

def DisplayBinaryResults(engineered_df):
    st.header("Binary Feature Analysis")

    binary_columns = st.session_state["binary_columns"]

    selected_binary = st.selectbox(
        "Select a binary feature",
        binary_columns
    )

    chart_data = pd.crosstab(
        engineered_df[selected_binary],
        engineered_df["label"],
        normalize="columns"
    ) * 100

    chart_data = chart_data.rename(
        columns={0: "Legitimate", 1: "Phishing"}
    )

    chart_data = chart_data.reset_index().melt(
        id_vars=selected_binary,
        var_name="Email Classification",
        value_name="Percentage"
    )

    chart_data[selected_binary] = chart_data[selected_binary].map({
        0: "Doesn't have",
        1: "Has"
    })

    fig = px.bar(
        chart_data,
        x=selected_binary,
        y="Percentage",
        color="Email Classification",
        barmode="group",
        title=f"{selected_binary.replace('_', ' ').title()} by Email Classification",
        labels={
            selected_binary: selected_binary.replace("_", " ").title(),
            "Percentage": "Percentage of emails (%)"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

def DisplayNumericalResults(engineered_df):
    st.header("Numerical Feature Analysis")

    numerical_columns = st.session_state["numerical_columns"]

    selected_numerical = st.selectbox(
        "Select a numerical feature",
        numerical_columns
    )

    fig = px.box(
        engineered_df,
        x="label",
        y=selected_numerical,
        color="label",
        points=False,
        labels={
            "label": "Email Classification",
            selected_numerical: selected_numerical.replace("_", " ").title()
        },
        category_orders={"label": [0, 1]}
    )

    fig.update_xaxes(
        tickvals=[0, 1],
        ticktext=["Legitimate", "Phishing"]
    )

    st.plotly_chart(fig, use_container_width=True)


st.title("🛡️Exploratory Data Analysis")

if "combined_df_cleaned" not in st.session_state:
    st.warning("Upload and clean a dataset first.")
    st.stop()

if "engineered_df" not in st.session_state:
    train_df = st.session_state["train_df"]
    test_df = st.session_state["test_df"]

    train_engineered_df = EngineerFeatures(train_df)
    test_engineered_df = EngineerFeatures(test_df)

    st.session_state["train_df"] = train_engineered_df
    st.session_state["test_df"] = test_engineered_df

    engineered_df = pd.concat(
        [train_engineered_df, test_engineered_df],
        axis=0
    ).sort_index()
    st.session_state["engineered_df"] = engineered_df

else:
    engineered_df = st.session_state["engineered_df"]

st.subheader("Engineered Dataset")
st.dataframe(engineered_df.head(10), use_container_width=True)

DisplayCategoricalResults(engineered_df)
DisplayBinaryResults(engineered_df)
DisplayNumericalResults(engineered_df)
