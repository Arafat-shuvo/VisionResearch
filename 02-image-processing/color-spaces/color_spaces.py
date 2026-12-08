"""Convert an image between common color spaces."""
import argparse
from pathlib import Path
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output", default="color-space-results"); a = p.parse_args()
    image = cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    conversions = {
        "rgb": cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        "gray": cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        "hsv": cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
        "lab": cv2.cvtColor(image, cv2.COLOR_BGR2LAB),
        "ycrcb": cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb),
    }
    for name, array in conversions.items():
        cv2.imwrite(str(out / f"{name}.png"), array)
    print("Saved:", ", ".join(conversions))

if __name__ == "__main__": main()
