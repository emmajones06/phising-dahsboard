import streamlit as st
from sklearn.model_selection import train_test_split
import pandas as pd
from dateutil import parser
import re
import numpy as np
from functions.cleaning_functions import *


def CleanDF(df, progress_bar):
    df = df.copy()
##### DROP COLUMNS
    progress_bar.progress(30, text="Standardising: removing whitespace, standardising labels, attachment values and categories, converting numerical values, and handling empty subjects and bodies...")
    df = drop_columns(df)

##### STANDARDISING
    progress_bar.progress(30, text="Standardising: removing whitespace, standardising labels, attachment values and categories, converting numerical values, and handling empty subjects and bodies...")
    df = standardise_dataframe(df)    

##### STANDARDISE DATES
    progress_bar.progress(40, text="Standardising dates: converting dates into DD-MM-YYYY format...")
    df = standardise_dates(df)

##### BACKFILL DATES
    progress_bar.progress(50, text="Backfilling dates: filling missing dates using the next available date...")
    df = backfill_dates(df)

##### DROP RECORDS WITHOUT PHISHING LABEL
    progress_bar.progress(60, text="Drop missing label records: removing records without a recognised phishing label...")
    df = drop_missing_labels(df)

##### DROP DUPLICATES
    progress_bar.progress(70, text="Drop duplicates: removing identical email records...")
    df = drop_duplicates(df)
    return df

def AnonymiseDF(df, progress_bar):
    progress_bar.progress(85, text="Anonymising: replacing sender and receiver names, email addresses and phone numbers in email subjects and bodies...")
    anonymised_df = anonymise_df_text(df)
    anonymised_df = anonymise_df_emails(anonymised_df)
    anonymised_df = drop_names(anonymised_df)
    anonymised_df = drop_duplicates(anonymised_df)
    return anonymised_df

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

    return train_df, test_df

def RunCleaningPipeline(df):
    progress_bar = st.progress(0, text="Starting cleaning process...")
    cleaned_df = CleanDF(df, progress_bar)
    anonymised_df = AnonymiseDF(cleaned_df, progress_bar)

    progress_bar.progress(90, text="Splitting: separating the dataset into stratified training and testing sets...")
    train_df, test_df = SplitDF(anonymised_df)

    progress_bar.progress(95, text="Fill medians: calculating training-set medians and filling missing numerical values in training and testing data...")
    medians, train_df, test_df = calculate_medians(train_df, test_df)
    st.session_state["numerical_medians"] = medians
    st.session_state["train_df"] = train_df
    st.session_state["test_df"] = test_df

    progress_bar.progress(100, text="Cleaning and preprocessing complete!")

    # combine train and test datasets for overall analysis
    combined_df = pd.concat(
        [train_df, test_df],
        axis=0
    ).sort_index()
    st.session_state["combined_df_cleaned"] = combined_df

def DisplayCleaningResults():
    # display cleaning summary
    st.subheader("Cleaning Summary")
    combined_df = st.session_state["combined_df_cleaned"]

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

def DisplayPreCleaningResults(df):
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



st.title("🛡️Clean & Preprocess")
if "uploaded_df" not in st.session_state:
    st.warning("Upload a dataset first.")
    st.stop()

df = st.session_state["uploaded_df"]
st.write("Turn your messy dataset into a clean, EDA ready table!.")
DisplayPreCleaningResults(df)

if st.button("Clean Dataset", type="primary"):
    CleaningPipeline = RunCleaningPipeline(df)
if "combined_df_cleaned" in st.session_state:
    DisplayCleaningResults()
    

    

