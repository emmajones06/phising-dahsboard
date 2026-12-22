
import re
import numpy as np
import pandas as pd
from dateutil import parser

def standardise_date(value):
    if pd.isna(value):
        return pd.NA
    if str(value).strip() in ["000-00-00", "0000-00-00"]:
        return pd.NA
    try:
        date = parser.parse(str(value), dayfirst=True)
        return date.strftime("%d-%m-%Y")
    except (ValueError, TypeError, OverflowError):
        return pd.NA

def replace_name(text, name, placeholder):
    if pd.isna(text) or pd.isna(name):
        return text
    name = str(name).strip()
    if not name:
        return text
    text = str(text)
    # replace full name
    text = re.sub(
        rf"\b{re.escape(name)}\b",
        placeholder,
        text,
        flags=re.IGNORECASE
    )
    # replace individual first and last names
    for part in name.split():
        if len(part) >= 3:
            text = re.sub(
                rf"\b{re.escape(part)}\b",
                placeholder,
                text,
                flags=re.IGNORECASE
            )
    return text

def drop_columns(df):
    # remove email_id and message_id as just identifiers, spam score not sure how generated, send hour and language had no influence on label so dropped
    # sender name and reciever name dropped dropped to keep anonymous
    df = df.drop(columns=["email_id", "message_id", "language", "spam_score", "send_hour"], errors="ignore")
    return df

def standardise_dataframe(df):
    # remove whitespace from strings
    for column in df.select_dtypes(include="str").columns:
        df[column] = df[column].str.strip()

    # replace empty strings wiht missing values
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # standardise classification labels
    if "label" in df.columns:
        df["label"] = df["label"].astype("string").str.lower()
        label_mapping = {"legit": 0, "legitimate": 0, "safe": 0, "ham": 0, "0": 0, "phish": 1, "phishing": 1, "spam/phishing": 1, "1": 1}
        df["label"] = df["label"].map(label_mapping)

    # standardise hs_attachment
    df["has_attachment"] = (df["has_attachment"].astype("string").str.lower())
    attachment_mapping = {"y": 1, "yes": 1, "1": 1, "true": 1, "n": 0, "no": 0, "0": 0, "false": 0}
    df["has_attachment"] = df["has_attachment"].map(attachment_mapping).fillna(0)

    # standardise categorical columns
    categorical_columns = ["attachment_type", "spf_result", "dkim_result"]
    for column in categorical_columns:
        if column in df.columns:
            df[column] = df[column].astype("string").str.lower()
            df[column] = df[column].fillna("none")

    # standardise SPF results
    if "spf_result" in df.columns:
        df["spf_result"] = df["spf_result"].where(df["spf_result"].isin(["fail", "neutral", "none", "pass", "softfail"]), "none")

    # standardise DKIM results
    if "dkim_result" in df.columns:
        df["dkim_result"] = df["dkim_result"].where(df["dkim_result"].isin(["fail", "none", "pass"]), "none")

    # convert numerical columns to numeric data types
    integer_columns = ["num_links", "received_hops"]
    for column in integer_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        # replace decimal values with missing values
        fractional_values = (df[column].notna() & (df[column] % 1 != 0))
        df.loc[fractional_values, column] = pd.NA
        df[column] = df[column].astype("Int64")

    # convert decimal columns to numeric data types
    decimal_columns = ["email_size_kb"]
    for column in decimal_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # replace invalid negative and infinite values with missing values
    invalid_columns = ["num_links", "email_size_kb", "received_hops"]
    df = df.replace([np.inf, -np.inf], np.nan)

    for column in invalid_columns:
        invalid_values = df[column] < 0
        df.loc[invalid_values, column] = pd.NA

    # replace empty email bodies and subjects with ""
    for column in ["subject", "body"]:
        if column in df.columns:
            df[column] = df[column].fillna("")

    return df

def standardise_dates(df):
    df["date"] = df["date"].apply(standardise_date)
    return df

def backfill_dates(df):
    df["date"] = df["date"].bfill()
    return df

def drop_missing_labels(df):
    df = df.dropna(subset=["label"])
    return df

def drop_duplicates(df):
    df = df.drop_duplicates()
    return df

def anonymise_df_text(df):
    f = df.copy()
    EMAIL_FIND = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    PHONE_FIND = r"(?<!\w)(?:\+44\s?|\b0)(?:\d[\s().-]?){9,10}(?!\w)"
    text_cols = ["subject", "body"]

    for position, row in enumerate(df.itertuples(index=True)):
        index = row.Index
        names = [(row.sender_name, "[SN]"), (row.receiver_name, "[RN]")]

        # replace both names nd emails and numbers in subject and body
        for column in text_cols:
            if column in df.columns and pd.notna(df.at[index, column]):
                text = str(df.at[index, column])
                # Replace sender and receiver names
                for name, placeholder in names:
                    text = replace_name(text, name, placeholder)
                # Replace email addresses and phone numbers
                text = re.sub(EMAIL_FIND, "[EMAIL]", text)
                text = re.sub(PHONE_FIND, "[PHONE]", text)
                df.at[index, column] = text
    return df

def anonymise_df_emails(df):
    # keep email domains only
    email_columns = ["sender_email", "receiver_email", "reply_to"]
    for column in email_columns:
        if column in df.columns:
            df[column] = (df[column].astype("string").str.strip().str.split("@").str[-1].str.lower())
    return df

def drop_names(df):
    # remove name columns
    df = df.drop(columns=["sender_name", "receiver_name"], errors="ignore")
    return df

def calculate_medians(train_df, test_df):
    numerical_columns = ["num_links", "email_size_kb", "received_hops"]
    medians = {}
    for column in numerical_columns:
        if column in train_df.columns:
            median_value = train_df[column].median()
            medians[column] = median_value
            train_df[column] = train_df[column].fillna(median_value)
            test_df[column] = test_df[column].fillna(median_value)
    return medians, train_df, test_df