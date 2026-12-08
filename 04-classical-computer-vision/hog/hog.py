"""Extract a HOG descriptor from a 64x128 grayscale image."""
import argparse
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); a=p.parse_args()
    image=cv2.imread(a.image,cv2.IMREAD_GRAYSCALE)
    if image is None: raise FileNotFoundError(a.image)
    resized=cv2.resize(image,(64,128))
    hog=cv2.HOGDescriptor((64,128),(16,16),(8,8),(8,8),9)
    descriptor=hog.compute(resized)
    print("descriptor shape:",descriptor.shape,"L2 norm:",float(np.linalg.norm(descriptor)))

if __name__=="__main__": main()
