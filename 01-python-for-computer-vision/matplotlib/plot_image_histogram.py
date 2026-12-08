"""Display an image and its grayscale histogram."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def main():
    if len(sys.argv) > 1:
        image = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
    else:
        y, x = np.mgrid[0:256, 0:256]
        image = np.stack((x, y, (x + y) // 2), axis=-1).astype(np.uint8)
    gray = np.asarray(Image.fromarray(image).convert("L"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(image); axes[0].set_title("Input image"); axes[0].axis("off")
    axes[1].hist(gray.ravel(), bins=256, range=(0, 255))
    axes[1].set(title="Grayscale intensity histogram", xlabel="Intensity", ylabel="Pixels")
    fig.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
