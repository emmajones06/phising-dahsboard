import streamlit as st

st.set_page_config(
    page_title="Phishing Detection System",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Phishing Email Detection System")
st.write(
    "A dashboard for exploring email data, preprocessing, clustering, "
    "machine-learning evaluation and phishing detection."
)

st.subheader("Getting started")
st.write("Use the pages in the sidebar to move through the workflow.")
st.info(
    "Start with **Upload Dataset**. The uploaded CSV is kept in the "
    "current Streamlit session and can be accessed by the other pages."
)

if "uploaded_df" in st.session_state:
    df = st.session_state["uploaded_df"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", f"{len(df.columns):,}")
    col3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
else:
    st.warning("No dataset uploaded yet. Open **Upload Dataset** from the sidebar.")
