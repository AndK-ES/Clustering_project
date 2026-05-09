import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
import argparse

num_cols = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

def iqr(df, cols, k=1.5):
    q1 = df[cols].quantile(0.25)
    q3 = df[cols].quantile(0.75)
    iqr = q3 - q1
    lo = q1 - k * iqr
    hi = q3 + k * iqr

    mask = (df[cols] >= lo).all(axis=1) & (df[cols] <= hi).all(axis=1)
    return df.loc[mask].copy(), mask

def evaluate_clustering(data, labels):
    n_clusters = len(set(labels)) - (1 if -1 in set(labels) else 0)
    if n_clusters >= 2:
        return {
            "silhouette_score": silhouette_score(data, labels),
            "davies_bouldin_score": davies_bouldin_score(data, labels),
            "calinski_harabasz_score": calinski_harabasz_score(data, labels),
        }
    else:
        return {
            "silhouette_score": np.nan,
            "davies_bouldin_score": np.nan,
            "calinski_harabasz_score": np.nan,
        }


def run_experiments_iqr(data, out_path):
    results = []
    df = pd.DataFrame(data)
    X = df[num_cols].values

    # KMeans experiments
    for k in range(2, 9):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        metrics = evaluate_clustering(X, labels)
        results.append(
            {
                "método": "KMeans",
                "número de clusters": k,
                "linkage": np.nan,
                "eps": np.nan,
                "min_samples": np.nan,
                "inertia": kmeans.inertia_,
                "covariance_type": np.nan,
                **metrics,
            }
        )

    # Agglomerative Clustering experiments
    for link in ["single", "complete", "average", "ward"]:
        for k in range(2, 9):
            agg_clustering = AgglomerativeClustering(
                n_clusters=k, linkage=link, metric="euclidean"
            )
            labels = agg_clustering.fit_predict(X)
            metrics = evaluate_clustering(X, labels)
            results.append(
                {
                    "método": "Agglomerative Clustering",
                    "número de clusters": k,
                    "linkage": link,
                    "eps": np.nan,
                    "min_samples": np.nan,
                    "inertia": np.nan,
                    "covariance_type": np.nan,
                    **metrics,
                }
            )

    # DBSCAN experiments
    for eps in np.arange(1.0, 2.6, 0.1):
        for min_samples in [3, 5, 10]:
            dbs = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbs.fit_predict(X)
            metrics = evaluate_clustering(X, labels)
            results.append(
                {
                    "método": "DBSCAN",
                    "número de clusters": np.nan,
                    "linkage": np.nan,
                    "eps": eps,
                    "min_samples": min_samples,
                    "inertia": np.nan,
                    "covariance_type": np.nan,
                    **metrics,
                }
            )
    # Gaussian Mixture Model experiments
    for cov in ["full", "tied", "diag", "spherical"]:
        for k in range(2, 9):
            gmm = GaussianMixture(n_components=k, random_state=42, n_init=10, covariance_type=cov)
            labels = gmm.fit_predict(X)
            metrics = evaluate_clustering(X, labels)
            results.append(
                {
                    "método": "Gaussian Mixture",
                    "número de clusters": k,
                    "linkage": np.nan,
                    "eps": np.nan,
                    "min_samples": np.nan,
                    "inertia": np.nan,
                    "covariance_type": cov,
                    **metrics,
                }
            )

    res_df = pd.DataFrame(results)
    res_df.to_csv(out_path, index=False)
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path", type=str, default="Wholesale_customers_data_scaled.csv")
    parser.add_argument("--out_path", type=str, default="results_without_outliers.csv")
    parser.add_argument("--k", type=float, default=1.5, help="IQR multiplier for outlier detection")
    args = parser.parse_args()
    data = pd.read_csv(args.data_path)
    data_clean, mask = iqr(data, num_cols, k=1.5)
    removed = len(data) - len(data_clean)
    print(f"Removed {removed} outliers using IQR method with k={args.k}")
    run_experiments_iqr(data_clean, args.out_path)
    data_clean.to_csv("data/data_without_outliers.csv", index=False)
