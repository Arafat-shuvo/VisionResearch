"""Bounding-box IoU and simple anchor generation using NumPy."""
import numpy as np

def box_iou_xyxy(a, b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    lt=np.maximum(a[:2],b[:2]); rb=np.minimum(a[2:],b[2:])
    wh=np.maximum(0.0,rb-lt)
    inter=wh[0]*wh[1]
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(area_a+area_b-inter+1e-9)

def generate_anchors(center, sizes):
    cx,cy=center
    return np.array([[cx-w/2,cy-h/2,cx+w/2,cy+h/2] for w,h in sizes])

def main():
    gt=[20,30,100,120]
    anchors=generate_anchors((60,75),[(40,40),(80,90),(120,60)])
    print("Anchors (xyxy):\n",anchors)
    print("IoU with ground truth:",[round(box_iou_xyxy(a,gt),3) for a in anchors])

if __name__=="__main__": main()
