import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

def combine_features(numerical, encoded, subject_tfidf, body_tfidf):
    combined = hstack([
        csr_matrix(numerical),
        csr_matrix(encoded),
        subject_tfidf,
        body_tfidf
    ]).tocsr().astype("float32")

    return combined

def fit_transformers(train_df, categorical_columns):
    # apply tf-idf to subject and body
    subject_vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english"
    )
    subject_tfidf = subject_vectorizer.fit_transform(train_df["subject"])

    body_vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english"
    )
    body_tfidf = body_vectorizer.fit_transform(train_df["body"])

    # fit categorical hot encoding
    encoded_train = pd.get_dummies(train_df[categorical_columns],dtype=int)
    encoded_columns = encoded_train.columns.tolist()

    # fit numerical scaler
    numerical_columns = train_df.select_dtypes(include=["number"]).columns.drop("label", errors="ignore").tolist()
    scaler = StandardScaler(with_mean=False)
    numerical_scaled = scaler.fit_transform(train_df[numerical_columns])

    combined = combine_features(
        numerical_scaled,
        encoded_train,
        subject_tfidf,
        body_tfidf
    )

    # Fit SVD
    svd = TruncatedSVD(
        n_components=300,
        n_iter=3,
        random_state=42
    )
    X_train_reduced = svd.fit_transform(combined)

    return {
        "subject_vectorizer": subject_vectorizer,
        "body_vectorizer": body_vectorizer,
        "encoded_columns": encoded_columns,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "scaler": scaler,
        "svd": svd
    }, X_train_reduced


def transform_df(df, transformers):
    # tranform to tfidf
    subject_tfidf = transformers["subject_vectorizer"].transform(df["subject"])
    body_tfidf = transformers["body_vectorizer"].transform(df["body"])

    # hot encoding test df to match training df after encoding
    encoded = pd.get_dummies(df[transformers["categorical_columns"]], dtype=int)
    encoded = encoded.reindex(columns=transformers["encoded_columns"], fill_value=0)

    # numerical scaling
    numerical = df[transformers["numerical_columns"]]
    numerical_scaled = transformers["scaler"].transform(numerical)

    # combine features
    combined = combine_features(
        numerical_scaled,
        encoded,
        subject_tfidf,
        body_tfidf
    )

    # SVD
    reduced = transformers["svd"].transform(combined)
    return reduced


