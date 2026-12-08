"""Binary morphology: erosion, dilation, opening, and closing."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="morphology-results"); a = p.parse_args()
    gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if gray is None: raise FileNotFoundError(a.image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    results = {"binary": binary, "eroded": cv2.erode(binary, kernel), "dilated": cv2.dilate(binary, kernel),
               "opened": cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel),
               "closed": cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)}
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    for n, im in results.items(): cv2.imwrite(str(out / f"{n}.png"), im)
    print("Saved morphology results to", out)

if __name__ == "__main__": main()
