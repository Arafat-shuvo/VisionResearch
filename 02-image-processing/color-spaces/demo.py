"""Compare RGB, HSV and Lab representations with OpenCV."""
import cv2
import numpy as np

def main():
    image = np.zeros((180, 260, 3), np.uint8)
    image[:] = (30, 110, 210)  # BGR
    cv2.circle(image, (130, 90), 55, (40, 210, 70), -1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    print("BGR/HSV/Lab shapes:", image.shape, hsv.shape, lab.shape)
    print("Center BGR, HSV, Lab:", image[90,130].tolist(), hsv[90,130].tolist(), lab[90,130].tolist())

if __name__ == "__main__": main()
