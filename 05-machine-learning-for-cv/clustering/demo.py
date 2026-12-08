"""K-Means clustering of image-like feature vectors."""
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import adjusted_rand_score

def main():
    X, y = load_digits(return_X_y=True)
    model = make_pipeline(StandardScaler(), KMeans(n_clusters=10, n_init=10, random_state=42))
    cluster_ids = model.fit_predict(X)
    print("Cluster sizes:", __import__("numpy").bincount(cluster_ids))
    print("Adjusted Rand Index (external comparison only):", round(adjusted_rand_score(y, cluster_ids), 4))
    print("Note: cluster IDs are arbitrary and do not represent class labels.")

if __name__ == "__main__":
    main()
