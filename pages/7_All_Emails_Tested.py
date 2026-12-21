import streamlit as st

st.title("📬 All Emails Tested")

st.write("This page will run a saved model against every email in an uploaded dataset.")
if "uploaded_df" not in st.session_state:
    st.warning("Upload a dataset first using the Upload Dataset page.")
    st.stop()

df = st.session_state["uploaded_df"]
st.write(f"Dataset currently available: {len(df):,} rows.")
st.info(
    "Next step: connect the saved preprocessing pipeline and selected classifier, "
    "then display/filter predictions and provide a CSV download."
)
