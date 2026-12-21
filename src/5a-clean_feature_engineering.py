
import pandas as pd
from pathlib import Path

# Load feature-engineered dataset
project_folder = Path(__file__).resolve().parent.parent
input_file = project_folder / "data" / "processed" / "phishing_features_v2.csv"
output_file = project_folder / "data" / "processed" / "phishing_model_ready.csv"

df = pd.read_csv(input_file)

# Fill missing numerical values
df["num_links"] = df["num_links"].fillna(df["num_links"].median())
df["email_size_kb"] = df["email_size_kb"].fillna(df["email_size_kb"].median())
df["received_hops"] = df["received_hops"].fillna(df["received_hops"].median())

df["reply_domain_match"] = df["reply_domain_match"].fillna("Missing")

# Fill missing subject and body with empty strings
df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")

# Check the number of unique categorical values
categorical_columns = [
    "attachment_type",
    "spf_result",
    "dkim_result",
    "sender_domain",
    "sender_tld",
    "reply_to_domain",
    "reply_to_tld"
]

for column in categorical_columns:
    print(column, ":", df[column].nunique(), "unique values")



# Save cleaned dataset
df.to_csv(output_file, index=False)

# Display results
print("Feature cleaning complete.")
print("Final dataset shape:", df.shape)

print("\nMissing values:")
print(df.isna().sum())

print("\nData types:")
print(df.dtypes)

print("\nSaved to:", output_file)

