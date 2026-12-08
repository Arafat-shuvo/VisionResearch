"""Global, Otsu and adaptive thresholding examples."""
import cv2
import numpy as np

def main():
    y,x=np.mgrid[:180,:240]
    image=np.clip(80 + 100*(x>120) + 35*np.sin(y/18) + np.random.default_rng(2).normal(0,8,(180,240)),0,255).astype(np.uint8)
    _, global_t=cv2.threshold(image,120,255,cv2.THRESH_BINARY)
    _, otsu=cv2.threshold(image,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    adaptive=cv2.adaptiveThreshold(image,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,5)
    for n,a in [("threshold-global",global_t),("threshold-otsu",otsu),("threshold-adaptive",adaptive)]: cv2.imwrite(n+".png",a)
    print("Saved three threshold outputs.")

if __name__ == "__main__": main()
