"""Basic image transformations using Pillow and NumPy."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

def process(path: Path, output: Path):
    image = Image.open(path).convert("RGB")
    image = ImageOps.exif_transpose(image)
    array = np.asarray(image)
    h, w = array.shape[:2]
    crop = array[h//4:3*h//4, w//4:3*w//4]
    normalized = array.astype(np.float32) / 255.0
    print(f"Original: {w}x{h}; dtype={array.dtype}; normalized={normalized.min():.2f}..{normalized.max():.2f}")
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(output / "original.png")
    Image.fromarray(crop).save(output / "center_crop.png")
    Image.fromarray(array[:, ::-1]).save(output / "horizontal_flip.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path); parser.add_argument("--output", type=Path, default=Path("outputs/python-image"))
    args = parser.parse_args(); process(args.image, args.output)
