import cv2, numpy as np

def main():
    image=np.zeros((240,320),np.uint8); cv2.rectangle(image,(50,40),(270,200),180,3); cv2.line(image,(50,40),(270,200),255,3)
    r=cv2.dilate(cv2.cornerHarris(np.float32(image),2,3,.04),None); result=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR); result[r>.01*r.max()]=(0,0,255)
    cv2.imwrite('harris-result.png',result); print('Saved harris-result.png')
if __name__=='__main__': main()
