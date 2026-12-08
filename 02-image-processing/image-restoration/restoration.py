"""Denoising and simple inpainting demonstration."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="restoration-results"); a = p.parse_args()
    image = cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    gaussian = cv2.GaussianBlur(image, (5, 5), 0)
    median = cv2.medianBlur(image, 5)
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape; cv2.line(mask, (w//4, h//2), (3*w//4, h//2), 255, max(1, min(h, w)//100))
    repaired = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    for n, im in {"gaussian_denoise": gaussian, "median_denoise": median, "inpainted": repaired}.items(): cv2.imwrite(str(out / f"{n}.png"), im)
    print("Note: this is a simple classical baseline, not learned image restoration.")

if __name__ == "__main__": main()
