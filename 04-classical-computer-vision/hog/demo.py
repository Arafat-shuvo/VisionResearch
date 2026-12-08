import cv2, numpy as np

def main():
    image=np.zeros((128,64),np.uint8); cv2.circle(image,(32,25),12,255,-1); cv2.rectangle(image,(20,38),(44,105),180,-1)
    hog=cv2.HOGDescriptor(); descriptor=hog.compute(image); print('HOG descriptor length:',descriptor.size)
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()); boxes,weights=hog.detectMultiScale(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)); print('Detected regions:',len(boxes))
if __name__=='__main__': main()
