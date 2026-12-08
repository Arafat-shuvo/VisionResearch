"""Greedy class-agnostic non-maximum suppression and IoU evaluation primitive."""
import numpy as np

def iou_xyxy(a,b):
    lt=np.maximum(a[:2],b[:2]); rb=np.minimum(a[2:],b[2:])
    wh=np.maximum(0,rb-lt); inter=wh[0]*wh[1]
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(area_a+area_b-inter+1e-9)

def nms(boxes,scores,iou_threshold=.5):
    boxes=np.asarray(boxes,float); scores=np.asarray(scores,float)
    order=np.argsort(scores)[::-1]; keep=[]
    while order.size:
        idx=int(order[0]); keep.append(idx)
        rest=order[1:]
        order=np.array([j for j in rest if iou_xyxy(boxes[idx],boxes[j]) <= iou_threshold],dtype=int)
    return keep

def main():
    boxes=np.array([[10,10,80,80],[14,12,78,82],[100,100,150,150]],float)
    scores=np.array([.95,.82,.77])
    print("Kept prediction indices:",nms(boxes,scores,.5))
    print("NMS is a post-processing step; evaluate final detections against ground truth for AP/mAP.")

if __name__=="__main__": main()
