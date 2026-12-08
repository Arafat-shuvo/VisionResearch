"""Visualize RGB channels and grayscale intensity."""
import argparse
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); args = p.parse_args()
    image = np.asarray(Image.open(args.image).convert("RGB"))
    fig, ax = plt.subplots(1, 4, figsize=(14, 4))
    ax[0].imshow(image); ax[0].set_title("RGB")
    for i, name in enumerate(("Red", "Green", "Blue")):
        channel = np.zeros_like(image); channel[..., i] = image[..., i]
        ax[i + 1].imshow(channel); ax[i + 1].set_title(name)
    for a in ax: a.axis("off")
    fig.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
