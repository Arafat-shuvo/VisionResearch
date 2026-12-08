"""Basic image operations using Pillow and NumPy."""
import argparse
import numpy as np
from PIL import Image, ImageOps, ImageEnhance

def process(image: Image.Image) -> dict:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    return {
        "original": rgb,
        "grayscale": ImageOps.grayscale(rgb),
        "flipped": ImageOps.mirror(rgb),
        "thumbnail": ImageOps.fit(rgb, (256, 256)),
        "brightened": ImageEnhance.Brightness(rgb).enhance(1.25),
        "channel_means": arr.mean(axis=(0, 1)).round(2).tolist(),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to an image")
    parser.add_argument("--output", default="image-ops")
    args = parser.parse_args()
    result = process(Image.open(args.image))
    from pathlib import Path
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for name, value in result.items():
        if isinstance(value, Image.Image):
            value.save(out / f"{name}.png")
        else:
            print(f"{name}: {value}")
    print(f"Saved outputs to {out.resolve()}")

if __name__ == "__main__":
    main()
