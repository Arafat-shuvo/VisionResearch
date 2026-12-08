"""Demonstrate erosion, dilation, opening and closing."""
import cv2
import numpy as np

def main():
    mask=np.zeros((180,240),np.uint8); cv2.rectangle(mask,(45,35),(190,145),255,-1)
    rng=np.random.default_rng(3); ys=rng.integers(0,180,120); xs=rng.integers(0,240,120); mask[ys,xs]=255
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    outputs={"eroded":cv2.erode(mask,kernel),"dilated":cv2.dilate(mask,kernel),
             "opened":cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel),"closed":cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)}
    for n,a in outputs.items(): cv2.imwrite(n+".png",a)
    print("Saved morphology result images.")

if __name__ == "__main__": main()
