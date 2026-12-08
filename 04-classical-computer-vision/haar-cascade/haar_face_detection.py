"""Face detection using OpenCV's bundled Haar cascade."""
import argparse
import cv2

def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--scale-factor",type=float,default=1.1); a=p.parse_args()
    image=cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    path=cv2.data.haarcascades+"haarcascade_frontalface_default.xml"
    detector=cv2.CascadeClassifier(path)
    if detector.empty(): raise RuntimeError("Failed to load cascade: "+path)
    boxes=detector.detectMultiScale(gray,scaleFactor=a.scale_factor,minNeighbors=5,minSize=(30,30))
    for x,y,w,h in boxes: cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)
    print("faces:",len(boxes))
    cv2.imshow("Haar cascade",image); cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__": main()
