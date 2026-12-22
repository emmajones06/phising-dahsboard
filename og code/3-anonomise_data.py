import pandas as pd
import hashlib
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

input_file = project_folder / "data" / "processed" / "phishing_cleaned.csv"
output_file = project_folder / "data" / "processed" / "phishing_private.csv"

df = pd.read_csv(input_file)

# Keep integer columns as integers
int_columns = ["num_links", "has_attachment", "received_hops", "send_hour", "label"]

for column in int_columns:
    df[column] = df[column].astype("Int64")

# Replace names in the subject and body with their hashes
for column in ["subject", "body"]:
    df[column] = [
        str(text).replace(str(sender), hashlib.sha256(str(sender).lower().encode()).hexdigest())
                 .replace(str(receiver), hashlib.sha256(str(receiver).lower().encode()).hexdigest())
        if pd.notna(text) else text
        for text, sender, receiver in zip(
            df[column], df["sender_name"], df["receiver_name"]
        )
    ]


# Hash sender and receiver names
for column in ["sender_name", "receiver_name"]:
    df[column] = df[column].apply(
        lambda x: hashlib.sha256(str(x).lower().encode()).hexdigest()
        if pd.notna(x) else x
    )


# Hash email usernames while keeping the domains
for column in ["sender_email", "receiver_email", "reply_to"]:
    df[column] = df[column].apply(
        lambda x: hashlib.sha256(x.split("@")[0].lower().encode()).hexdigest() + "@" + x.split("@")[1]
        if pd.notna(x) and "@" in x else x
    )


# Save privacy-processed dataset
df.to_csv(output_file, index=False)

print("Privacy processing complete.")
print("Dataset shape:", df.shape)
print("Saved as phishing_private.csv")