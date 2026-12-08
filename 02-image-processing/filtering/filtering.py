"""Compare spatial smoothing filters."""
import argparse
from pathlib import Path
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="filter-results"); a = p.parse_args()
    image = cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    results = {
        "box": cv2.blur(image, (5, 5)),
        "gaussian": cv2.GaussianBlur(image, (5, 5), 0),
        "median": cv2.medianBlur(image, 5),
        "bilateral": cv2.bilateralFilter(image, 9, 75, 75),
    }
    for name, result in results.items(): cv2.imwrite(str(out / f"{name}.png"), result)
    print("Saved filter outputs to", out)

if __name__ == "__main__": main()
