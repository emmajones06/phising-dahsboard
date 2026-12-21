import streamlit as st

st.title("🧹 Clean & Preprocess")

if "uploaded_df" not in st.session_state:
    st.warning("Upload a dataset first using the Upload Dataset page.")
    st.stop()

df = st.session_state["uploaded_df"]
st.write("This page will contain the cleaning and preprocessing workflow.")
st.subheader("Current dataset")
st.write(f"Rows: {len(df):,} | Columns: {len(df.columns):,}")
st.dataframe(df.head(10), use_container_width=True)

st.info(
    "Next step: add the cleaning operations from your existing coursework scripts "
    "here. We will preserve the uploaded dataset and create a separate cleaned copy."
)
