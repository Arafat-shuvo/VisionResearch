import cv2
import numpy as np

def test_color_conversion_preserves_spatial_shape():
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (12, 16)

def test_binary_threshold_has_only_two_values():
    image = np.array([[0, 50], [150, 255]], dtype=np.uint8)
    _, mask = cv2.threshold(image, 100, 255, cv2.THRESH_BINARY)
    assert set(np.unique(mask)).issubset({0, 255})

def test_uint8_normalization_range():
    image = np.array([0, 127, 255], dtype=np.uint8)
    normalized = image.astype(np.float32) / 255.0
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
