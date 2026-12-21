import streamlit as st
import pandas as pd

st.title("📁 Upload Dataset")
st.write("Upload a CSV file containing your email dataset.")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    help="The file is read into this Streamlit session; it is not automatically saved to disk."
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state["uploaded_df"] = df
        st.session_state["uploaded_filename"] = uploaded_file.name

        st.success(f"Uploaded: {uploaded_file.name}")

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
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")
else:
    st.info("Choose a CSV file above to begin.")
    if "uploaded_df" in st.session_state:
        st.caption(f"Current session dataset: {st.session_state.get('uploaded_filename', 'Uploaded CSV')}")
