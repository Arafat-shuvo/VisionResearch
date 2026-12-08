"""Sobel, Laplacian, and Canny edge detection."""
import argparse
from pathlib import Path
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="edge-results"); a = p.parse_args()
    gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if gray is None: raise FileNotFoundError(a.image)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    lap = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_32F))
    canny = cv2.Canny(gray, 100, 200)
    for n, im in {"sobel": sobel, "laplacian": lap, "canny": canny}.items(): cv2.imwrite(str(out / f"{n}.png"), im)
    print("Saved edge maps to", out)

if __name__ == "__main__": main()
