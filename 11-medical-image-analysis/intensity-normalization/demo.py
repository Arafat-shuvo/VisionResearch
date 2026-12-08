"""Compare z-score and percentile clipping for a synthetic MRI-like volume."""
import numpy as np

def zscore(volume,mask=None,eps=1e-8):
    values=volume[mask] if mask is not None else volume.ravel()
    mean,std=float(values.mean()),float(values.std())
    return (volume-mean)/(std+eps)

def percentile_clip(volume,low=1,high=99):
    lo,hi=np.percentile(volume,[low,high])
    return np.clip(volume,lo,hi)

def main():
    rng=np.random.default_rng(12)
    vol=rng.normal(100,25,(32,64,64)).astype(np.float32)
    vol[vol<0]=0; vol[0,0,0]=1000
    norm=zscore(vol,vol>0)
    clipped=percentile_clip(vol)
    print("Input range:",float(vol.min()),float(vol.max()))
    print("Z-score mean/std (nonzero):",round(float(norm[vol>0].mean()),3),round(float(norm[vol>0].std()),3))
    print("Clipped range:",float(clipped.min()),float(clipped.max()))

if __name__=="__main__": main()
