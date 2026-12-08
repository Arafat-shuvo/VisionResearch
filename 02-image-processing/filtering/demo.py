"""Gaussian, median and sharpening filters on a synthetic noisy image."""
import cv2
import numpy as np

def main():
    rng = np.random.default_rng(7)
    clean = np.zeros((180, 240), np.uint8); cv2.rectangle(clean, (45,35), (195,145), 180, -1)
    noisy = np.clip(clean.astype(float) + rng.normal(0, 22, clean.shape), 0, 255).astype(np.uint8)
    gaussian = cv2.GaussianBlur(noisy, (5,5), 1.2)
    median = cv2.medianBlur(noisy, 5)
    sharp = cv2.addWeighted(noisy, 1.5, cv2.GaussianBlur(noisy,(0,0),2), -.5, 0)
    for name, img in [("noisy",noisy),("gaussian",gaussian),("median",median),("sharpened",sharp)]:
        cv2.imwrite(f"{name}.png", img)
    print("Saved noisy.png, gaussian.png, median.png, sharpened.png")

if __name__ == "__main__": main()
