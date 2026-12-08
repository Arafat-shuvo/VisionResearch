"""Otsu thresholding and marker-based watershed segmentation."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def watershed_segment(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    blurred=cv2.GaussianBlur(gray,(5,5),0)
    _,binary=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    kernel=np.ones((3,3),np.uint8)
    opening=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel,iterations=2)
    sure_bg=cv2.dilate(opening,kernel,iterations=3)
    distance=cv2.distanceTransform(opening,cv2.DIST_L2,5)
    _,sure_fg=cv2.threshold(distance,0.5*distance.max(),255,0)
    unknown=cv2.subtract(sure_bg,np.uint8(sure_fg))
    _,markers=cv2.connectedComponents(np.uint8(sure_fg))
    markers=markers+1; markers[unknown==255]=0
    markers=cv2.watershed(image.copy(),markers)
    result=image.copy(); result[markers==-1]=(0,0,255)
    return binary,result,markers

def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--output",default="segmentation-results"); a=p.parse_args()
    image=cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    binary,boundaries,markers=watershed_segment(image)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(out/"otsu_binary.png"),binary); cv2.imwrite(str(out/"watershed_boundaries.png"),boundaries)
    print("Watershed labels:",len(np.unique(markers)),"saved to",out)

if __name__=="__main__": main()
