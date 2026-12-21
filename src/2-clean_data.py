
import pandas as pd
from dateutil import parser
from pathlib import Path

# Load original dataset
project_folder = Path(__file__).resolve().parent.parent
input_file = project_folder /"data"/"raw"/"phishing_dataset.csv"
output_file = project_folder /"data"/"processed"/"phishing_cleaned.csv"

df = pd.read_csv(input_file, na_values=["?", "N/A", "n/a", "NULL", "null"])

original_shape = df.shape
original_missing = df.isna().sum().sum()
print("Original dataset shape:", original_shape)
cleaning_stats = {}

# Remove whitespace from text columns
for column in df.select_dtypes(include="str").columns:
    df[column] = df[column].str.strip()

# Replace empty strings with missing values
df = df.replace(r"^\s*$", pd.NA, regex=True)

# Remove email_id as just a dataset identifier
df = df.drop(columns=["email_id", "message_id"])

# Standardise classification labels
df["label"] = df["label"].astype("string").str.lower()
label_mapping = {"legit": 0, "legitimate": 0, "safe": 0, "ham": 0, "0": 0, "phish": 1, "phishing": 1, "spam/phishing": 1, "1": 1}

unrecognised_labels = (df["label"].notna() & ~df["label"].isin(label_mapping)).sum()
df["label"] = df["label"].map(label_mapping).astype("Int64")
cleaning_stats["Unrecognised labels"] = unrecognised_labels

# Standardise attachment indicators
df["has_attachment"] = (df["has_attachment"].astype("string").str.lower())
attachment_mapping = {"y": 1, "yes": 1, "1": 1, "true": 1, "n": 0, "no": 0, "0": 0, "false": 0}

unrecognised_attachments = (df["has_attachment"].notna() & ~df["has_attachment"].isin(attachment_mapping)).sum()
df["has_attachment"] = (df["has_attachment"].map(attachment_mapping).astype("Int64"))
cleaning_stats["Unrecognised attachment values"] = unrecognised_attachments

# Standardise categorical columns
categorical_columns = ["attachment_type", "spf_result", "dkim_result", "language"]

for column in categorical_columns:
    df[column] = df[column].str.lower()

# Convert numerical columns to numeric data types
integer_columns = ["num_links", "received_hops", "send_hour"]

for column in integer_columns:
    original_values = df[column].copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    cleaning_stats[f"{column} non-numeric values"] = (original_values.notna() & df[column].isna()).sum()

    # Replace decimal values with missing values
    fractional_values = (df[column].notna() & (df[column] % 1 != 0))
    cleaning_stats[f"{column} non-whole numbers"] = (fractional_values.sum())
    df.loc[fractional_values, column] = pd.NA
    df[column] = df[column].astype("Int64")

# Convert decimal columns to numeric data types
decimal_columns = ["email_size_kb", "spam_score"]

for column in decimal_columns:
    original_values = df[column].copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    cleaning_stats[f"{column} non-numeric values"] = (original_values.notna() & df[column].isna()).sum()

# Replace invalid negative values with missing values
invalid_columns = ["num_links", "email_size_kb", "received_hops"]

for column in invalid_columns:
    invalid_values = df[column] < 0
    cleaning_stats[f"{column} negative values"] = (invalid_values.sum())
    df.loc[invalid_values, column] = pd.NA

# Check send_hour values
invalid_hours = ((df["send_hour"] < 0) | (df["send_hour"] > 23))
cleaning_stats["Invalid send_hour values"] = (invalid_hours.sum())
df.loc[invalid_hours, "send_hour"] = pd.NA

# Standardise dates while keeping timezone information
original_dates = df["date"].copy()

def standardise_date(value):
    if pd.isna(value):
        return pd.NA

    if str(value).strip() in ["000-00-00", "0000-00-00"]:
        return pd.NA

    try:
        date = parser.parse(str(value), dayfirst="/" in str(value))
        return date.isoformat(sep=" ")
    except (ValueError, TypeError, OverflowError):
        return pd.NA

df["date"] = df["date"].apply(standardise_date)
cleaning_stats["Invalid dates"] = (original_dates.notna() & df["date"].isna()).sum()

# Remove duplicate records after standardisation
original_rows = len(df)
df = df.drop_duplicates()
duplicates_removed = original_rows - len(df)

# Remove unnecessary columns
df = df.drop(columns=["spam_score", "language"])

# Backfill missing dates
df["date"] = df["date"].bfill()

# Display cleaning results
print("\nCLEANING RESULTS")
print("-" * 60)

print("Original dataset shape:", original_shape)
print("Final dataset shape:", df.shape)
print("Duplicate rows removed:", duplicates_removed)

print("\nCleaning statistics:")
for description, count in cleaning_stats.items():
    print(f"{description}: {count}")

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isna().sum())

print("\nLabel distribution:")
print(df["label"].value_counts(dropna=False))

print("\nAttachment distribution:")
print(df["has_attachment"].value_counts(dropna=False))

print("\nRemaining duplicate rows:")
print(df.duplicated().sum())

print("\nNegative values remaining:")
for column in invalid_columns:
    print(column, (df[column] < 0).sum())

print("\nInvalid send_hour values remaining:")
print(
    ((df["send_hour"] < 0) | (df["send_hour"] > 23)).sum()
)

# Save cleaned dataset
output_file.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_file, index=False)

