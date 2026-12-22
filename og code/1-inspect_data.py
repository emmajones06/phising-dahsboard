import pandas as pd

df = pd.read_csv("../data/raw/phishing_dataset.csv")
#df = pd.read_csv("../data/processed/phishing_cleaned.csv")

print("-" * 60)
print("Phishing Dataset")
print("-" * 60)

# Whole dataset overview
print("\nDataset Overview")
print("-" * 60)
print("Dataset shape:", df.shape)
print("No. of rows:", len(df))
print("No. of columns:", len(df.columns))
print("\nData Types")
print(df.dtypes)

# Missing values overview
print("\nMissing Values")
print("-" * 60)
missing = pd.DataFrame({"Missing Values": df.isnull().sum(), "Percentage Missing": (df.isnull().sum() / len(df)) * 100})
print(missing)
print("\nTotal missing values:", df.isnull().sum().sum())

# Duplicate values overview
print("\nDuplicate Records")
print("-" * 60)
print("Exact duplicate rows:", df.duplicated().sum())
print("Duplicate email IDs:", df["email_id"].duplicated().sum())
print("Duplicate message IDs:", df["message_id"].duplicated().sum())
print("Unique email IDs:", df["email_id"].nunique())
print("Unique message IDs:", df["message_id"].nunique())

# Categorical value overview
print("\nCategorical Value Counts")
print("-" * 60)
categorical_columns = ["label", "has_attachment", "attachment_type", "spf_result", "dkim_result", "language"]

for column in categorical_columns:
    print("\n")
    print(df[column].value_counts(dropna=False))

# Numerical data inspection
print("\nNumerical Data Statistics")
print("-" * 60)
numerical_columns = df.select_dtypes(include="number").columns
print(df[numerical_columns].describe())

# Date inspection
print("\nDate Inspection")
print("-" * 60)
print("Missing dates:", df["date"].isnull().sum())
print("\nExample date values:")
print(df["date"].dropna().head(15).to_string(index=False))

