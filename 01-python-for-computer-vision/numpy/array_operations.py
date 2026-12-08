"""NumPy fundamentals for image arrays. Run: python array_operations.py"""
import numpy as np

def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale an image to [0, 1] as float32; constant arrays become zeros."""
    image = np.asarray(image, dtype=np.float32)
    lo, hi = float(image.min()), float(image.max())
    if hi == lo:
        return np.zeros_like(image, dtype=np.float32)
    return (image - lo) / (hi - lo)

def main():
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    print("shape:", image.shape, "dtype:", image.dtype)
    print("red-channel shape:", image[..., 0].shape)
    print("top-left crop:\n", image[:2, :3, :])
    normalized = normalize_image(image)
    print("normalized range:", normalized.min(), normalized.max())
    print("channel means:", image.mean(axis=(0, 1)))

if __name__ == "__main__":
    main()
