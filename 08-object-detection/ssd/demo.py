"""SSD-style default-box center/size to corner conversion."""
import numpy as np

def cxcywh_to_xyxy(boxes):
    boxes=np.asarray(boxes,dtype=float)
    cx,cy,w,h=boxes.T
    return np.stack([cx-w/2,cy-h/2,cx+w/2,cy+h/2],axis=1)

def main():
    default_boxes=np.array([[.5,.5,.2,.3],[.25,.4,.1,.1],[.7,.6,.25,.2]])
    corners=cxcywh_to_xyxy(default_boxes)
    print("Normalized default boxes (xyxy):\n",np.round(corners,3))
    print("SSD concept: predict class scores and box offsets relative to default boxes.")

if __name__=="__main__": main()
