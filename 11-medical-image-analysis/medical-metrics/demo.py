"""Per-case Dice and HD95 example for binary 3D masks (SciPy required)."""
import numpy as np
from scipy.ndimage import distance_transform_edt

def dice(a,b):
    a=np.asarray(a,bool); b=np.asarray(b,bool)
    if not a.any() and not b.any(): return 1.0
    return 2*np.logical_and(a,b).sum()/(a.sum()+b.sum()+1e-8)

def hd95(a,b,spacing=(1,1,1)):
    a=np.asarray(a,bool); b=np.asarray(b,bool)
    if not a.any() or not b.any(): return float("inf")
    da=distance_transform_edt(~a,sampling=spacing)[b]
    db=distance_transform_edt(~b,sampling=spacing)[a]
    return float(np.percentile(np.concatenate([da,db]),95))

def main():
    a=np.zeros((24,32,32),bool); b=np.zeros_like(a)
    a[5:15,8:20,8:20]=1; b[6:16,8:20,9:21]=1
    spacing=(1.5,.8,.8)
    print("Dice:",round(dice(a,b),4))
    print("HD95 (mm):",round(hd95(a,b,spacing),3))
    print("Spacing order must match array-axis order.")

if __name__=="__main__": main()
