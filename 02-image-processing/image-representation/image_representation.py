"""Inspect digital image representation."""
import sys
import cv2
import numpy as np

def main():
    if len(sys.argv) > 1:
        image = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
        if image is None: raise FileNotFoundError(sys.argv[1])
    else:
        image = np.zeros((128, 192, 3), dtype=np.uint8)
        image[:, :64] = (0, 0, 255); image[:, 64:128] = (0, 255, 0); image[:, 128:] = (255, 0, 0)
    print("shape:", image.shape, "dtype:", image.dtype)
    print("dimensions:", image.shape[:2], "channels:", 1 if image.ndim == 2 else image.shape[2])
    print("intensity range:", int(image.min()), int(image.max()))
    print("memory (KiB):", round(image.nbytes / 1024, 2))

if __name__ == "__main__": main()
