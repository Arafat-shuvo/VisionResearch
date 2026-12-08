"""Greedy IoU association of detections across two frames (toy tracker)."""
import numpy as np

def iou(a,b):
    lt=np.maximum(a[:2],b[:2]); rb=np.minimum(a[2:],b[2:])
    wh=np.maximum(0,rb-lt); inter=wh[0]*wh[1]
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); ab=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(aa+ab-inter+1e-9)

def associate(previous,current,threshold=.3):
    matches=[]; used=set()
    for i,a in enumerate(previous):
        candidates=[(iou(a,b),j) for j,b in enumerate(current) if j not in used]
        if candidates:
            score,j=max(candidates)
            if score>=threshold: matches.append((i,j,score)); used.add(j)
    return matches

def main():
    prev=np.array([[10,10,50,60],[100,20,140,70]],float)
    curr=np.array([[13,12,53,62],[105,20,145,70]],float)
    print("Matches:",[(i,j,round(s,3)) for i,j,s in associate(prev,curr)])

if __name__=="__main__": main()
