import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="CyberSecure Analytics Phishing Detection System",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️CyberSecure Analytics : Phishing Email Detection System")
st.write(
    "Begin by uploading your phishing datatset below to initiate the phishing detection process."
)

st.subheader("Upload Dataset")
st.write("Please select your phishing dataset (.csv) below.") 

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        #df = df.head(5000)
        st.session_state["uploaded_df"] = df
        st.session_state["uploaded_filename"] = uploaded_file.name

        st.success(f"Uploaded: {uploaded_file.name}")

    except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")

if "uploaded_df" in st.session_state:
        df = st.session_state["uploaded_df"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{len(df):,}")
        col2.metric("Columns", f"{len(df.columns):,}")
        col3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")

        st.subheader("Dataset preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Missing values by column")
        missing = df.isna().sum().rename("Missing values").to_frame()
        missing["Missing (%)"] = (missing["Missing values"] / max(len(df), 1) * 100).round(2)
        st.dataframe(missing, use_container_width=True)

        st.subheader("Column information")
        info = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(dtype) for dtype in df.dtypes],
            "Non-missing values": [int(df[col].notna().sum()) for col in df.columns]
        })
        st.dataframe(info, use_container_width=True)

        st.caption("Only the first 20 rows are displayed in the preview.")
    
else:
    st.info("Choose a CSV file above to begin.")

