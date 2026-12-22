import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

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

    # save fitted transformers for live email detection
    st.session_state["subject_vectorizer"] = subject_vectorizer
    st.session_state["body_vectorizer"] = body_vectorizer
    st.session_state["encoded_columns"] = encoded_train.columns.tolist()
    st.session_state["numerical_columns"] = numerical_columns.tolist()
    st.session_state["scaler"] = scaler
    st.session_state["svd"] = svd

    st.session_state["X_train_reduced"] = X_train_reduced
    st.session_state["X_test_reduced"] = X_test_reduced
    st.session_state["y_train"] = y_train
    st.session_state["y_test"] = y_test
    st.session_state["data_transformed"] = True


def CalculateWCSS(X_train_reduced, max_k):
    wcss = []
    for k in range(1, max_k + 1):
        km = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )
        km.fit(X_train_reduced)
        wcss.append(km.inertia_)
    return wcss

def PlotElbow(wcss, max_k):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, max_k + 1), wcss, marker="o")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("WCSS (Inertia)")
    ax.set_title("Elbow Method for K-Means")
    ax.set_xticks(range(1, max_k + 1))
    ax.grid()
    st.pyplot(fig)
    plt.close(fig)

def CalculateSilhouette(X_train_reduced, max_k=10):
    silhouette_values = []
    for k in range(2, max_k + 1):
        km = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )
        labels = km.fit_predict(X_train_reduced)
        score = silhouette_score(
            X_train_reduced,
            labels,
            sample_size=10000,
            random_state=42
        )
        silhouette_values.append(score)
    best_k = silhouette_values.index(max(silhouette_values)) + 2
    return silhouette_values, best_k

def PlotSilhouette(silhouette_values, max_k):
    fig, ax = plt.subplots(figsize=(8, 5))
    k_values = range(2, max_k + 1)
    ax.plot(k_values, silhouette_values, marker="o")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Method")
    ax.set_xticks(k_values)
    ax.grid()
    st.pyplot(fig)
    plt.close(fig)

def TrainKMeans(X_train_reduced, best_k):
    model = KMeans(
        n_clusters=best_k,
        n_init=10,
        random_state=42
    )
    labels = model.fit_predict(X_train_reduced)
    return labels

def DisplayClusters(X_train_reduced, y_train, labels, best_k):
    st.subheader("K-Means Cluster Visualisation")
    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(
        X_train_reduced[:, 0],
        X_train_reduced[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.6
    )
    ax.set_title(f"K-Means ({best_k} Clusters)")
    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Cluster Results: Legitimate vs Phishing")
    results = pd.crosstab(
        labels,
        y_train
    )
    results.columns = ["Legitimate", "Phishing"]
    results["Total"] = results.sum(axis=1)
    results.index.name = "Cluster"
    st.dataframe(results, use_container_width=True)

def CalculateKDistance(X_train_reduced):
    min_samples = 5
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X_train_reduced)
    distances, _ = nn.kneighbors(X_train_reduced)
    k_distances = np.sort(distances[:, -1])
    return k_distances

def PlotKDistance(k_distances, min_samples):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_distances)
    ax.set_xlabel("Data Points (sorted)")
    ax.set_ylabel(f"Distance to {min_samples}th Nearest Neighbour")
    ax.set_title("DBSCAN K-Distance Graph")
    ax.grid()
    st.pyplot(fig)
    plt.close(fig)

def TrainDBSCAN(X_train_reduced, eps, min_samples):
    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )
    labels = model.fit_predict(X_train_reduced)
    return model, labels


def DisplayDBSCAN(X_train_reduced, y_train, labels):
    st.subheader("DBSCAN Cluster Visualisation")

    total_clusters = len(set(labels) - {-1})
    noise_count = np.sum(labels == -1)
    col1, col2= st.columns(2)
    col1.metric("Number of clusters", total_clusters)
    col2.metric("Noise points", int(noise_count))

    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(
        X_train_reduced[:, 0],
        X_train_reduced[:, 1],
        c=labels,
        cmap="viridis",
        s=5,
        alpha=0.6
    )
    ax.set_title("DBSCAN Clustering")
    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    st.pyplot(fig)
    plt.close(fig)

    # Legitimate vs phishing results
    st.subheader("Cluster Results: Legitimate vs Phishing")
    results = pd.crosstab(
        pd.Series(labels, index=y_train.index, name="Cluster"),
        y_train
    )
    results.columns = ["Legitimate", "Phishing"]
    results["Total"] = results.sum(axis=1)

    results.index = [
        "Noise (-1)" if cluster == -1 else f"Cluster {cluster}"
        for cluster in results.index
    ]
    st.dataframe(results, use_container_width=True)


def KMeansTab():
    st.subheader("K-Means Clustering")
    
    # 1. K-Means parameters
    st.subheader("1. K-Means Parameters")
    # Select maximum K
    max_k = st.slider(
        "Maximum number of clusters:",
        min_value=3,
        max_value=10,
        value=7
    )

    st.info(
        "The best K is automatically selected using the highest silhouette score (calculated fom a sample of up to 10,000 observations)."
    )

    # 2. Elbow Method
    st.subheader("2. Elbow Graph and Silhouette Graph")
    with st.spinner("Calculating WCSS..."):
        wcss = CalculateWCSS(X_train_reduced, max_k)
    PlotElbow(wcss, max_k)

    # Silhouette Method
    with st.spinner("Calculating silhouette scores..."):
        silhouette_values, best_k = CalculateSilhouette(
            X_train_reduced,
            max_k
        )
    PlotSilhouette(silhouette_values, max_k)
    st.success(f"Best K based on silhouette score: {best_k}")

    # 3. Train final K-Means model
    st.subheader("3. K-Means Clustering")
    with st.spinner("Training final K-Means model..."):
        labels = TrainKMeans(
            X_train_reduced,
            best_k
        )

    # 4. Display clusters and actual label comparison
    DisplayClusters(
        X_train_reduced,
        y_train,
        labels,
        best_k
    )

def DBScanTab():
    st.subheader("DBSCAN Clustering")
    
    # DBSCAN parameters
    st.subheader("1. DBSCAN Parameters")
    eps = st.slider(
        "Epsilon (eps):",
        min_value=0.5,
        max_value=10.0,
        value=5.0,
        step=0.5
    )
    min_samples = 5

    st.info(
        "The set minimum samples is 5 for DBSCAN."
    )

    # K-distance graph
    st.subheader("2. K-Distance Graph")
    with st.spinner("Calculating nearest-neighbour distances..."):
        k_distances = CalculateKDistance(X_train_reduced)
    PlotKDistance(k_distances, min_samples)

    # Train DBSCAN
    st.subheader("3. DBSCAN Results")
    with st.spinner("Training DBSCAN..."):
        model, labels = TrainDBSCAN(
            X_train_reduced,
            eps,
            min_samples
        )

    # display db scan clusters
    DisplayDBSCAN(
        X_train_reduced,
        y_train,
        labels
    )


st.title("🛡️Clustering")

if "engineered_df" not in st.session_state:
    st.warning("Complete data cleaning and feature engineering first.")
    st.stop()

df = st.session_state["engineered_df"]
st.subheader("Dataset for Clustering")
st.write("Original dataset shape:", df.shape)

train_df = st.session_state["train_df"]
test_df = st.session_state["test_df"]
TransformClusteringData(train_df, test_df)

# Retrieve transformed training data
X_train_reduced = st.session_state["X_train_reduced"]
y_train = st.session_state["y_train"]

st.write("Reduced training dataset shape:", X_train_reduced.shape)

tab1, tab2 = st.tabs(["K-Means", "DBSCAN"])

with tab1:
    KMeansTab()

with tab2:
    DBScanTab() 
    