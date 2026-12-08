"""Extract simple color-histogram features from synthetic RGB images."""
import numpy as np

def color_histogram(image: np.ndarray, bins: int = 8) -> np.ndarray:
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3)")
    features = [np.histogram(image[..., c], bins=bins, range=(0, 1), density=True)[0]
                for c in range(3)]
    return np.concatenate(features).astype(np.float32)

def main():
    rng = np.random.default_rng(42)
    images = [np.clip(rng.normal(mean, .12, (64, 64, 3)), 0, 1)
              for mean in (.25, .5, .75)]
    X = np.stack([color_histogram(img) for img in images])
    print("Feature matrix:", X.shape, "(samples, 3 x histogram bins)")
    print("First feature vector:", np.round(X[0], 3))

if __name__ == "__main__":
    main()
