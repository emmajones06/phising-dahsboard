import streamlit as st
from sklearn.model_selection import train_test_split
import pandas as pd
from dateutil import parser
import re
import numpy as np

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

def CleanDF(df, progress_bar):
    df = df.copy()
##### DROP COLUMNS
    progress_bar.progress(30, text="Standardising: removing whitespace, standardising labels, attachment values and categories, converting numerical values, and handling empty subjects and bodies...")
    # remove email_id and message_id as just identifiers, spam score not sure how generated, send hour and language had no influence on label so dropped
    # sender name and reciever name dropped dropped to keep anonymous
    df = df.drop(columns=["email_id", "message_id", "language", "spam_score", "send_hour"], errors="ignore")

##### STANDARDISING
    progress_bar.progress(30, text="Standardising: removing whitespace, standardising labels, attachment values and categories, converting numerical values, and handling empty subjects and bodies...")
    # remove whitespace from strings
    for column in df.select_dtypes(include="str").columns:
        df[column] = df[column].str.strip()

    # replace empty strings wiht missing values
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # standardise classification labels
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
        df[column] = df[column].astype("string").str.lower()
        if column in df.columns:
            df[column] = df[column].fillna("none")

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

##### STANDARDISE DATES
    progress_bar.progress(40, text="Standardising dates: converting dates into DD-MM-YYYY format...")
    df["date"] = df["date"].apply(standardise_date)

##### BACKFILL DATES
    progress_bar.progress(50, text="Backfilling dates: filling missing dates using the next available date...")
    df["date"] = df["date"].bfill()

##### DROP RECORDS WITHOUT PHISHING LABEL
    progress_bar.progress(60, text="Drop missing label records: removing records without a recognised phishing label...")
    df = df.dropna(subset=["label"])

##### DROP DUPLICATES
    progress_bar.progress(70, text="Drop duplicates: removing identical email records...")
    df = df.drop_duplicates()

    return df

def AnonymiseDF(df, progress_bar):
    progress_bar.progress(85, text="Anonymising: replacing sender and receiver names, email addresses and phone numbers in email subjects and bodies...")

    EMAIL_FIND = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    PHONE_FIND = r"(?<!\w)(?:\+44\s?|\b0)(?:\d[\s().-]?){9,10}(?!\w)"
    df = df.copy()

    text_cols = ["subject", "body"]
    total = len(df)

    for position, row in enumerate(df.itertuples(index=True)):
        index = row.Index
        names = [
            (row.sender_name, "[SN]"),
            (row.receiver_name, "[RN]")
        ]

        # replace both names in subject and body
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

    # keep email domains only
    email_columns = ["sender_email", "receiver_email", "reply_to"]
    for column in email_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .str.split("@")
                .str[-1]
                .str.lower()
            )

    # remove name columns
    df = df.drop(
        columns=["sender_name", "receiver_name"],
        errors="ignore"
    )
    df = df.drop_duplicates()
    return df

def SplitDF(df):
    # seperate label from features
    X = df.drop(columns=["label"])
    y = df["label"]

    # 80-20 train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # put the features and labels back together
    train_df = X_train.copy()
    train_df["label"] = y_train

    test_df = X_test.copy()
    test_df["label"] = y_test

    # store train and test datasets
    st.session_state["train_df"] = train_df
    st.session_state["test_df"] = test_df

def RunCleaningPipeline(df):
    progress_bar = st.progress(0, text="Starting cleaning process...")
    
    cleaned_df = CleanDF(df, progress_bar)
    anonymised_df = AnonymiseDF(cleaned_df, progress_bar)

    progress_bar.progress(90, text="Splitting: separating the dataset into stratified training and testing sets...")
    SplitDF(anonymised_df)

    train_df = st.session_state["train_df"]
    test_df = st.session_state["test_df"]

    progress_bar.progress(95, text="Fill medians: calculating training-set medians and filling missing numerical values in training and testing data...")

    numerical_columns = [
        "num_links",
        "email_size_kb",
        "received_hops"
    ]

    st.session_state["numerical_medians"] = {}

    for column in numerical_columns:
        median_value = train_df[column].median()
        st.session_state["numerical_medians"][column] = median_value
        train_df[column] = train_df[column].fillna(median_value)
        test_df[column] = test_df[column].fillna(median_value)

    progress_bar.progress(100, text="Cleaning and preprocessing complete!")

    # combine train and test datasets for overall analysis
    combined_df = pd.concat(
        [train_df, test_df],
        axis=0
    ).sort_index()

    st.session_state["combined_df_cleaned"] = combined_df

    cleaning_steps = pd.DataFrame({
        "Cleaning Step": ["Drop columns", "Standardising", "Standardising dates", "Backfilling dates", "Remove missing labels", "Drop duplicates", "Anonymisation",
            "Train-test split", "Median imputation"],
        "What it did": [
            "Removed email_id, message_id, language, spam_score and send_hour.",
            "Removed whitespace, standardised labels and attachment values, standardised categories, filled missing categories with 'none', and handled empty subjects and bodies.",
            "Converted dates into DD-MM-YYYY format.",
            "Filled missing dates using the next available date.",
            "Removed records without a recognised phishing label.",
            "Removed duplicate email records, including duplicates created after anonymisation.",
            "Replaced sender and receiver names, email addresses and phone numbers with placeholders. Kept email domains only.",
            "Separated the dataset into 80% training and 20% testing data.",
            "Filled missing numerical values using medians from the training data."
        ]
    })
    st.session_state["cleaning_steps"] = cleaning_steps

def DisplayCleaningResults():
    # display cleaning summary
    st.subheader("Cleaning Summary")
    combined_df = st.session_state["combined_df_cleaned"]
    cleaning_steps = st.session_state["cleaning_steps"]

    st.dataframe(cleaning_steps, hide_index=True, use_container_width=True)

    # display updated dataset statistics
    st.subheader("Dataset Statistics After Cleaning")
    col1, col2, col3 = st.columns(3)
    col1.metric("Records", f"{len(combined_df):,}")
    col2.metric("Columns", f"{len(combined_df.columns):,}")
    col3.metric("Missing Values", f"{int(combined_df.isna().sum().sum()):,}")

    st.subheader("Missing Values After Cleaning")
    cleaned_missing = combined_df.isna().sum()
    cleaned_missing_df = cleaned_missing.reset_index()
    cleaned_missing_df.columns = ["Column", "Missing Values"]
    st.bar_chart(
        cleaned_missing_df,
        x="Column",
        y="Missing Values"
    )   

    # display post cleaning data
    st.dataframe(combined_df.head(10), use_container_width=True)
    st.success("Dataset cleaned, split and missing numerical values imputed!")

st.title("🛡️Clean & Preprocess")

if "uploaded_df" not in st.session_state:
    st.warning("Upload a dataset first.")
    st.stop()

df = st.session_state["uploaded_df"]
st.write("Turn your messy dataset into a clean, EDA ready table!.")
st.subheader("Current dataset")

# display precleaning stats
col1, col2, col3 = st.columns(3)
col1.metric("Rows", f"{len(df):,}")
col2.metric("Columns", f"{len(df.columns):,}")
col3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")

# calculate missing values per column
missing_values = df.replace(r"^\s*$", pd.NA, regex=True).isna().sum()

# prepare graph data
missing_df = missing_values.reset_index()
missing_df.columns = ["Column", "Missing Values"]

st.subheader("Missing Values Per Column")

st.bar_chart(
    missing_df,
    x="Column",
    y="Missing Values"
)

# display precleaning data
st.dataframe(df.head(10), use_container_width=True)

if st.button("Clean Dataset", type="primary"):
    CleaningPipeline = RunCleaningPipeline(df)
if "combined_df_cleaned" in st.session_state:
    DisplayCleaningResults()
    

    

