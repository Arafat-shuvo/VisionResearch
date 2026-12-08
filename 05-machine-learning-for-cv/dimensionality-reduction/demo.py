"""PCA on a toy image-feature matrix; fit only on training data in real projects."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def main():
    X, y = load_digits(return_X_y=True)
    model = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=42))
    Z = model.fit_transform(X)
    pca = model.named_steps["pca"]
    print("Original shape:", X.shape, "Reduced shape:", Z.shape)
    print("Explained variance ratio:", np.round(pca.explained_variance_ratio_, 4))
    print("Labels:", np.unique(y))

if __name__ == "__main__":
    main()
