import streamlit as st
import pandas as pd
import plotly.express as px

st.title("📊 Exploratory Data Analysis")

if "uploaded_df" not in st.session_state:
    st.warning("Upload a dataset first using the Upload Dataset page.")
    st.stop()

df = st.session_state["uploaded_df"]
st.subheader("Dataset overview")
c1, c2 = st.columns(2)
c1.metric("Emails", f"{len(df):,}")
c2.metric("Features", f"{len(df.columns):,}")

st.subheader("Missing values")
missing = df.isna().sum().sort_values(ascending=False)
missing = missing[missing > 0]
if len(missing):
    fig = px.bar(
        x=missing.index, y=missing.values,
        labels={"x": "Column", "y": "Missing values"},
        title="Missing values by column"
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.success("No missing values detected.")

st.subheader("Column distributions")
selected_column = st.selectbox("Choose a column", df.columns)
if pd.api.types.is_numeric_dtype(df[selected_column]):
    fig = px.histogram(df, x=selected_column, title=f"Distribution of {selected_column}")
    st.plotly_chart(fig, use_container_width=True)
else:
    counts = df[selected_column].fillna("Missing").astype(str).value_counts().head(20)
    fig = px.bar(
        x=counts.index, y=counts.values,
        labels={"x": selected_column, "y": "Count"},
        title=f"Most common values in {selected_column}"
    )
    st.plotly_chart(fig, use_container_width=True)

st.caption("These are generic starting charts. We will add coursework-specific phishing comparisons once we confirm your column names.")
