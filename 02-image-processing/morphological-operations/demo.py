import cv2, numpy as np

def main():
    mask=np.zeros((180,240),np.uint8); cv2.rectangle(mask,(45,35),(190,145),255,-1); rng=np.random.default_rng(3); mask[rng.integers(0,180,120),rng.integers(0,240,120)]=255
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    for n,v in [('eroded',cv2.erode(mask,k)),('dilated',cv2.dilate(mask,k)),('opened',cv2.morphologyEx(mask,cv2.MORPH_OPEN,k)),('closed',cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k))]: cv2.imwrite(n+'.png',v)
    print('Saved erosion, dilation, opening and closing results.')
if __name__=='__main__': main()
