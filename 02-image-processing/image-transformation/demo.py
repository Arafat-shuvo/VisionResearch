import cv2, numpy as np

def main():
    image=np.zeros((180,240,3),np.uint8); cv2.rectangle(image,(55,40),(185,140),(30,180,240),-1); h,w=image.shape[:2]
    resized=cv2.resize(image,(w//2,h//2),interpolation=cv2.INTER_AREA)
    rotated=cv2.warpAffine(image,cv2.getRotationMatrix2D((w/2,h/2),20,1),(w,h))
    src=np.float32([[30,20],[210,20],[20,160],[220,160]]); dst=np.float32([[45,35],[195,15],[35,150],[205,165]])
    persp=cv2.warpPerspective(image,cv2.getPerspectiveTransform(src,dst),(w,h))
    for n,v in [('resized',resized),('rotated',rotated),('perspective',persp)]: cv2.imwrite(n+'.png',v)
    print('Saved resized, rotated and perspective outputs.')
if __name__=='__main__': main()
