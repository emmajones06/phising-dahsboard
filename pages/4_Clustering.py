
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD

def TransformClusteringData(train_df, test_df):
    if "data_transformed" in st.session_state:
        return
    
    # separate features and target
    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]
    X_test = test_df.drop(columns=["label"])
    y_test = test_df["label"]

    # apply tf-idf to subject and body
    subject_vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english"
    )
    subject_train_tfidf = subject_vectorizer.fit_transform(X_train["subject"])
    subject_test_tfidf = subject_vectorizer.transform(X_test["subject"])

    body_vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english"
    )
    body_train_tfidf = body_vectorizer.fit_transform(X_train["body"])
    body_test_tfidf = body_vectorizer.transform(X_test["body"])

    # categorical transformation using one-hot encoding
    categorical_columns = st.session_state["categorical_columns"]
    encoded_train = pd.get_dummies(X_train[categorical_columns],dtype=int)
    encoded_test = pd.get_dummies(X_test[categorical_columns],dtype=int)

    encoded_train, encoded_test = encoded_train.align(
        encoded_test,
        join="left",
        axis=1,
        fill_value=0
    )

    # numerical transformation using scaling
    numerical_columns = train_df.select_dtypes(include=["number"]).columns.drop("label")
    numerical_train = X_train[numerical_columns]
    numerical_test = X_test[numerical_columns]

    scaler = StandardScaler(with_mean=False)
    numerical_train_scaled = scaler.fit_transform(numerical_train)
    numerical_test_scaled = scaler.transform(numerical_test)

    # combine all transformed features
    X_train_final = hstack([
        csr_matrix(numerical_train_scaled),
        csr_matrix(encoded_train),
        subject_train_tfidf,
        body_train_tfidf
    ]).tocsr()

    X_test_final = hstack([
        csr_matrix(numerical_test_scaled),
        csr_matrix(encoded_test),
        subject_test_tfidf,
        body_test_tfidf
    ]).tocsr()

    # reduce memory usage 
    X_train_final = X_train_final.astype("float32")
    X_test_final = X_test_final.astype("float32")

    # apply dimensionality reduction
    svd = TruncatedSVD(
        n_components=300,
        n_iter=3,
        random_state=42
    )
    X_train_reduced = svd.fit_transform(X_train_final)
    X_test_reduced = svd.transform(X_test_final)

    st.session_state["X_train_reduced"] = X_train_reduced
    st.session_state["X_test_reduced"] = X_test_reduced
    st.session_state["y_train"] = y_train
    st.session_state["y_test"] = y_test
    st.session_state["data_transformed"] = True

st.title("🛡️ Clustering")

if "engineered_df" not in st.session_state:
    st.warning("Complete data cleaning and feature engineering first.")
    st.stop()

df = st.session_state["engineered_df"]

st.subheader("Dataset for Clustering")

st.write("Original dataset shape:", df.shape)

st.dataframe(df.head(10), use_container_width=True)

train_df = st.session_state["train_df"]
test_df = st.session_state["test_df"]
TransformClusteringData(train_df, test_df)

