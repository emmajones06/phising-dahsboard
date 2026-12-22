import streamlit as st
from functions.cleaning_functions import *
from functions.feature_engineering_functions import *
from functions.transformation_functions import transform_df


def ProcessEmail(df):
    df =standardise_dataframe(df)
    df =standardise_dates(df)
    df = anonymise_df_text(df)
    df = anonymise_df_emails(df)
    df = drop_names(df)
    numerical_columns = ["num_links", "email_size_kb", "received_hops"]
    medians = st.session_state["numerical_medians"]
    for column in numerical_columns:
        df[column] = df[column].fillna(medians[column])
    df = engineer_features(df)
    return df

def TransformEmail(df):
    transformers = st.session_state["transformers"]
    transformed_df = transform_df(df, transformers)
    return transformed_df

def PredictEmail(transformed_email, selected_model):
    model = st.session_state["trained_models"][selected_model]
    prediction = model.predict(transformed_email)[0]
    probability = model.predict_proba(transformed_email)[0]
    confidence = probability[list(model.classes_).index(prediction)] * 100
    return prediction, confidence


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

selected_model = st.selectbox(
    "Select a model",
    list(st.session_state["trained_models"].keys())
)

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
    email_df = ProcessEmail(email_df)
    transformed_email = TransformEmail(email_df)
    prediction, confidence = PredictEmail(transformed_email, selected_model)
    
    if prediction == 1:
        st.error("This email has been classified as PHISHING.")
    else:
        st.success("This email has been classified as LEGITIMATE.")

    st.metric("Prediction confidence", f"{confidence:.2f}%")