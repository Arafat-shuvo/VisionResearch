import cv2, numpy as np

def main():
    image=np.zeros((180,240),np.uint8); cv2.rectangle(image,(35,30),(205,150),180,-1); cv2.circle(image,(120,90),35,255,-1)
    gx=cv2.Sobel(image,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(image,cv2.CV_32F,0,1,ksize=3)
    cv2.imwrite('sobel-magnitude.png',cv2.convertScaleAbs(cv2.magnitude(gx,gy))); cv2.imwrite('canny-edges.png',cv2.Canny(image,60,150))
    print('Saved Sobel magnitude and Canny edges.')
if __name__=='__main__': main()
