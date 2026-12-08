import cv2, numpy as np

def main():
    y,x=np.mgrid[:180,:240]; rng=np.random.default_rng(2); image=np.clip(80+100*(x>120)+35*np.sin(y/18)+rng.normal(0,8,(180,240)),0,255).astype(np.uint8)
    _,g=cv2.threshold(image,120,255,cv2.THRESH_BINARY); _,o=cv2.threshold(image,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); a=cv2.adaptiveThreshold(image,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,5)
    for n,v in [('global',g),('otsu',o),('adaptive',a)]: cv2.imwrite(f'threshold-{n}.png',v)
    print('Saved three threshold outputs.')
if __name__=='__main__': main()
