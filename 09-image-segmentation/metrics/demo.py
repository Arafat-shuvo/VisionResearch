"""Binary and multiclass segmentation metrics with explicit empty-mask handling."""
import numpy as np

def dice_score(pred, target, eps=1e-7):
    pred=np.asarray(pred,dtype=bool); target=np.asarray(target,dtype=bool)
    if pred.sum()==0 and target.sum()==0: return 1.0
    return float(2*np.logical_and(pred,target).sum()/(pred.sum()+target.sum()+eps))

def iou_score(pred,target,eps=1e-7):
    pred=np.asarray(pred,dtype=bool); target=np.asarray(target,dtype=bool)
    union=np.logical_or(pred,target).sum()
    return 1.0 if union==0 else float(np.logical_and(pred,target).sum()/(union+eps))

def main():
    target=np.zeros((64,64),bool); target[15:42,18:45]=1
    pred=np.zeros_like(target); pred[18:44,20:47]=1
    print(f"Dice: {dice_score(pred,target):.4f}")
    print(f"IoU:  {iou_score(pred,target):.4f}")
    print("Both empty masks Dice:",dice_score(np.zeros((4,4)),np.zeros((4,4))))

if __name__=="__main__": main()
