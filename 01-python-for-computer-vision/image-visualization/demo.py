"""Create a synthetic image/mask overlay visualization."""
import numpy as np
import matplotlib.pyplot as plt

def main():
    h, w = 220, 300
    y, x = np.mgrid[:h, :w]
    image = np.stack((x / w, y / h, np.full_like(x, .35) / 1), axis=-1)
    mask = ((x - 150)**2 / 75**2 + (y - 110)**2 / 55**2) < 1
    overlay = image.copy()
    overlay[mask] = .5 * overlay[mask] + .5 * np.array([1., .1, .1])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
    ax[0].imshow(image); ax[0].set_title("Image")
    ax[1].imshow(mask, cmap="gray", interpolation="nearest"); ax[1].set_title("Binary mask")
    ax[2].imshow(overlay); ax[2].set_title("Overlay")
    for a in ax: a.axis("off")
    fig.tight_layout(); plt.show()

if __name__ == "__main__": main()
