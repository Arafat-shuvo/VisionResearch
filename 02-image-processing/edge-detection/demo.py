"""Compare Sobel gradients and Canny edges."""
import cv2
import numpy as np

def main():
    image = np.zeros((180,240), np.uint8)
    cv2.rectangle(image,(35,30),(205,150),180,-1); cv2.circle(image,(120,90),35,255,-1)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    edges = cv2.Canny(image, 60, 150)
    cv2.imwrite("sobel-magnitude.png", magnitude); cv2.imwrite("canny-edges.png", edges)
    print("Saved sobel-magnitude.png and canny-edges.png")

if __name__ == "__main__": main()
