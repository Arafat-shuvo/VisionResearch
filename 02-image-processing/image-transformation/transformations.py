"""Geometric image transformations."""
import argparse
from pathlib import Path
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="transform-results"); a = p.parse_args()
    image = cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    h, w = image.shape[:2]; center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, 15, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h))
    resized = cv2.resize(image, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    affine = cv2.warpAffine(image, cv2.getAffineTransform(
        __import__("numpy").float32([[0, 0], [w - 1, 0], [0, h - 1]]),
        __import__("numpy").float32([[0, 0], [w - 1, 20], [20, h - 1]])), (w, h))
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "rotated.png"), rotated); cv2.imwrite(str(out / "resized.png"), resized); cv2.imwrite(str(out / "affine.png"), affine)
    print("Saved geometric transforms to", out)

if __name__ == "__main__": main()
