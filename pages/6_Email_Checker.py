import pandas as pd
import streamlit as st


def CleanEmail(df):
    # Remove columns not used by the model
    df = df.drop(
        columns=["email_id", "message_id", "language", "spam_score", "send_hour"],
        errors="ignore"
    )

    # Remove whitespace from strings
    for column in df.select_dtypes(include="str").columns:
        df[column] = df[column].str.strip()

    # Replace empty strings with missing values
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # Standardise attachment values
    df["has_attachment"] = df["has_attachment"].astype("string").str.lower()

    attachment_mapping = {
        "y": 1, "yes": 1, "1": 1, "true": 1,
        "n": 0, "no": 0, "0": 0, "false": 0
    }

    df["has_attachment"] = df["has_attachment"].map(attachment_mapping)

    # Standardise categorical columns
    categorical_columns = ["attachment_type", "spf_result", "dkim_result"]

    for column in categorical_columns:
        df[column] = df[column].astype("string").str.lower()
        df[column] = df[column].fillna("none")

    # Convert integer columns
    integer_columns = ["num_links", "received_hops"]

    for column in integer_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

        fractional_values = df[column].notna() & (df[column] % 1 != 0)
        df.loc[fractional_values, column] = pd.NA

    # Convert decimal columns
    df["email_size_kb"] = pd.to_numeric(
        df["email_size_kb"], errors="coerce"
    )

    # Replace infinite and negative numerical values
    df = df.replace([np.inf, -np.inf], np.nan)

    invalid_columns = ["num_links", "email_size_kb", "received_hops"]

    for column in invalid_columns:
        df.loc[df[column] < 0, column] = pd.NA

    # Replace empty subjects and bodies
    for column in ["subject", "body"]:
        df[column] = df[column].fillna("")

    # Standardise date
    df["date"] = df["date"].apply(standardise_date)

    # Fill missing numerical values using training medians
    for column, median_value in st.session_state["numerical_medians"].items():
        df[column] = df[column].fillna(median_value)

    return df


st.title("🛡️ Email Checker")
st.write("Enter an email's details to check it for potential phishing.")

st.subheader("Email Details")

if "trained_models" not in st.session_state or not st.session_state["trained_models"]:
    st.warning("Please train at least one machine learning model before checking emails.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    sender_name = st.text_input("Sender name")
    receiver_name = st.text_input("Receiver name")
    sender_email = st.text_input("Sender email")

with col2:
    reply_to = st.text_input("Reply-to email")
    receiver_email = st.text_input("Receiver email")
    email_date = st.text_input("Email date")
    

st.subheader("Email Content")

body = st.text_area("Email body", height=220)
subject = st.text_input("Email subject")

col1, col2 = st.columns(2)

with col1:
    num_links = st.text_input("Number of links")
    has_attachment = st.text_input("Has attachment")

with col2:
    email_size_kb = st.text_input("Email size")
    attachment_type = st.text_input("Attachment type")

st.subheader("Email Security Information")

col1, col2, col3 = st.columns(3)

with col1:
    spf_result = st.text_input("SPF result")

with col2:
    dkim_result = st.text_input("DKIM")

with col3:
    received_hops = st.text_input("Received hops")

if st.button("Check email", type="primary"):

    email_df = pd.DataFrame([{
        "date": email_date,
        "sender_name": sender_name,
        "sender_email": sender_email,
        "reply_to": reply_to,
        "receiver_name": receiver_name,
        "receiver_email": receiver_email,
        "subject": subject,
        "body": body,
        "num_links": num_links,
        "has_attachment": has_attachment,
        "attachment_type": attachment_type,
        "email_size_kb": email_size_kb,
        "spf_result": spf_result,
        "dkim_result": dkim_result,
        "received_hops": received_hops
    }])
    st.write(email_df)