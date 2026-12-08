"""Farneback dense optical flow on two synthetic frames."""
import cv2
import numpy as np

def main():
    first=np.zeros((120,160),np.uint8)
    second=np.zeros_like(first)
    cv2.rectangle(first,(30,40),(70,80),255,-1)
    cv2.rectangle(second,(35,43),(75,83),255,-1)
    flow=cv2.calcOpticalFlowFarneback(first,second,None,.5,3,15,3,5,1.2,0)
    magnitude,angle=cv2.cartToPolar(flow[...,0],flow[...,1])
    mask=first>0
    print("Flow shape:",flow.shape)
    print("Mean motion magnitude in object region:",round(float(magnitude[mask].mean()),3))

if __name__=="__main__": main()
