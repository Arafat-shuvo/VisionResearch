"""Otsu and adaptive thresholding on a synthetic grayscale image."""
import cv2
import numpy as np

def main():
    rng=np.random.default_rng(4)
    image=np.full((160,200),35,np.uint8)
    cv2.circle(image,(65,75),38,180,-1)
    cv2.rectangle(image,(120,35),(180,125),220,-1)
    noisy=np.clip(image.astype(float)+rng.normal(0,12,image.shape),0,255).astype(np.uint8)
    otsu_t,otsu=cv2.threshold(noisy,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    adaptive=cv2.adaptiveThreshold(noisy,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY,31,4)
    print("Image:",noisy.shape,"Otsu threshold:",otsu_t,
          "Otsu foreground:",int(np.count_nonzero(otsu)),
          "Adaptive foreground:",int(np.count_nonzero(adaptive)))

if __name__=="__main__": main()
