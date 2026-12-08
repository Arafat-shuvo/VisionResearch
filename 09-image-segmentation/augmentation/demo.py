"""Synchronized image-mask flips; nearest-neighbor is required for label masks."""
import numpy as np

def horizontal_flip(image,mask):
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("Image and mask spatial dimensions must match")
    return np.flip(image,axis=1).copy(),np.flip(mask,axis=1).copy()

def main():
    image=np.zeros((4,6,3),np.uint8); mask=np.zeros((4,6),np.uint8)
    image[1:3,1:3]=255; mask[1:3,1:3]=1
    img2,mask2=horizontal_flip(image,mask)
    print("Image shape:",img2.shape,"mask shape:",mask2.shape)
    print("Mask labels preserved:",np.unique(mask2).tolist())

if __name__=="__main__": main()
