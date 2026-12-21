import streamlit as st

st.title("✉️ Email Checker")
st.write("Enter an email to check it for potential phishing indicators.")

subject = st.text_input("Email subject")
body = st.text_area("Email body", height=220)

if st.button("Check email", type="primary"):
    if not subject.strip() and not body.strip():
        st.warning("Enter a subject or email body first.")
    else:
        st.info(
            "The input form is ready. The prediction pipeline will be connected "
            "after we package the exact preprocessing steps used to train your models."
        )
