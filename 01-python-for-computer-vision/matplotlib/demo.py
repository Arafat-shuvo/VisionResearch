"""Plot a synthetic RGB image, channels and an intensity histogram."""
import numpy as np
import matplotlib.pyplot as plt

def main():
    y, x = np.mgrid[0:160, 0:200]
    rgb = np.stack((x / 199, y / 159, (x + y) / 358), axis=-1)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    axes[0, 0].imshow(rgb); axes[0, 0].set_title("RGB image")
    for i, name in enumerate(("Red", "Green", "Blue")):
        axes[0, 1].plot(rgb[..., i].ravel()[::20], label=name, alpha=.7)
    axes[0, 1].set_title("Sampled channel values"); axes[0, 1].legend()
    axes[1, 0].imshow(rgb[..., 0], cmap="gray"); axes[1, 0].set_title("Red channel")
    axes[1, 1].hist(rgb.mean(axis=2).ravel(), bins=40); axes[1, 1].set_title("Intensity histogram")
    axes[0, 0].axis("off"); axes[1, 0].axis("off")
    fig.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
