"""Illustrate two-stage detector proposal filtering with a toy proposal list."""
import numpy as np

def clip_boxes(boxes,width,height):
    out=np.asarray(boxes,dtype=float).copy()
    out[:,[0,2]]=np.clip(out[:,[0,2]],0,width)
    out[:,[1,3]]=np.clip(out[:,[1,3]],0,height)
    return out

def main():
    proposals=np.array([[-5,10,80,90],[30,25,120,130],[140,40,190,100]],float)
    clipped=clip_boxes(proposals,160,120)
    objectness=np.array([.92,.81,.35])
    keep=np.argsort(objectness)[::-1]
    print("Clipped region proposals:\n",clipped)
    print("Proposal ranking:",keep.tolist())
    print("Faster R-CNN concept: RPN proposes regions; RoI heads classify and refine boxes.")

if __name__=="__main__": main()
