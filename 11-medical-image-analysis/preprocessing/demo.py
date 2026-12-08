"""3D resampling with SciPy; use nearest-neighbor for segmentation labels."""
import numpy as np
from scipy.ndimage import zoom

def resample_to_spacing(volume,old_spacing,new_spacing,order=1):
    factors=np.asarray(old_spacing,dtype=float)/np.asarray(new_spacing,dtype=float)
    return zoom(volume,factors,order=order)

def main():
    volume=np.zeros((16,32,32),np.float32)
    volume[4:12,8:24,8:24]=1
    image=resample_to_spacing(volume,(2.0,1.0,1.0),(1.0,1.0,1.0),order=1)
    label=resample_to_spacing(volume,(2.0,1.0,1.0),(1.0,1.0,1.0),order=0)
    print("Original:",volume.shape,"resampled image:",image.shape,"label:",label.shape)
    print("Use order=0 for discrete masks; verify orientation and affine separately.")

if __name__=="__main__": main()
