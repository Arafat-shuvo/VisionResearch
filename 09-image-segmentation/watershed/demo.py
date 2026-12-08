"""Marker-based watershed segmentation using OpenCV."""
import cv2
import numpy as np

def main():
    image=np.zeros((180,240,3),np.uint8)
    cv2.circle(image,(85,90),48,(180,180,180),-1)
    cv2.circle(image,(145,90),42,(220,220,220),-1)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    kernel=np.ones((3,3),np.uint8)
    opening=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel,iterations=2)
    sure_bg=cv2.dilate(opening,kernel,iterations=3)
    dist=cv2.distanceTransform(opening,cv2.DIST_L2,5)
    _,sure_fg=cv2.threshold(dist,.45*dist.max(),255,0)
    sure_fg=np.uint8(sure_fg)
    unknown=cv2.subtract(sure_bg,sure_fg)
    count,markers=cv2.connectedComponents(sure_fg)
    markers=markers+1; markers[unknown==255]=0
    result=cv2.watershed(image,markers)
    print("Foreground components:",count-1,"Watershed boundary pixels:",int((result==-1).sum()))

if __name__=="__main__": main()
