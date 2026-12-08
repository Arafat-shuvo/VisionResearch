import argparse
from pathlib import Path
import cv2

def main(path: Path):
    image=cv2.imread(str(path))
    if image is None: raise FileNotFoundError(path)
    xml=Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'; detector=cv2.CascadeClassifier(str(xml))
    if detector.empty(): raise RuntimeError(f'Could not load cascade: {xml}')
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); faces=detector.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(30,30))
    for x,y,w,h in faces: cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)
    cv2.imwrite('haar-faces.png',image); print('faces:',len(faces))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image',type=Path); a=p.parse_args(); main(a.image)
