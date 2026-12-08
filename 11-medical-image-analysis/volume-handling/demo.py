"""Optional NIfTI volume loading; demonstrates affine and voxel spacing."""
from pathlib import Path
import numpy as np

def main():
    try:
        import nibabel as nib
    except ImportError:
        print("Optional dependency missing. Install with: pip install nibabel")
        return
    path=Path("sample_volume.nii.gz")
    if not path.exists():
        print("Place a NIfTI file at",path,"or edit this path in the script.")
        return
    image=nib.load(str(path))
    volume=image.get_fdata(dtype=np.float32)
    print("Shape:",volume.shape,"zooms (mm):",image.header.get_zooms()[:3])
    print("Affine:\n",image.affine)

if __name__=="__main__": main()
