"""Global, Otsu, and adaptive thresholding."""
import argparse
from pathlib import Path
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="threshold-results"); a = p.parse_args()
    gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if gray is None: raise FileNotFoundError(a.image)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    _, global_t = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 2)
    for n, im in {"global": global_t, "otsu": otsu, "adaptive": adaptive}.items(): cv2.imwrite(str(out / f"{n}.png"), im)
    print("Otsu threshold:", _)

if __name__ == "__main__": main()
