"""Decode a simplified YOLO-style grid prediction (illustrative, no model)."""
import numpy as np

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))

def decode_cell(tx,ty,tw,th,obj_logit,class_logits,cell_xy,grid_size,image_size):
    gx,gy=cell_xy; width,height=image_size
    cx=(sigmoid(tx)+gx)/grid_size*width
    cy=(sigmoid(ty)+gy)/grid_size*height
    bw=np.exp(np.clip(tw,-10,10))/grid_size*width
    bh=np.exp(np.clip(th,-10,10))/grid_size*height
    probs=sigmoid(np.asarray(class_logits))
    return [cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],float(sigmoid(obj_logit)*probs.max()),int(probs.argmax())

def main():
    box,score,label=decode_cell(.2,-.4,0.1,-.2,2.0,[1.2,-.5,.1],(3,2),7,(640,640))
    print("Decoded box xyxy:",np.round(box,2),"confidence:",round(score,4),"class index:",label)
    print("This is a simplified teaching decoder; real YOLO versions use version-specific heads.")

if __name__=="__main__": main()
