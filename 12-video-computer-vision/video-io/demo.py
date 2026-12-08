"""Create and read back a tiny synthetic video using OpenCV."""
from pathlib import Path
import cv2
import numpy as np

def main():
    path=Path("synthetic_cv_demo.avi")
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(160,120))
    if not writer.isOpened():
        raise RuntimeError("Could not create video; check OpenCV video codec support.")
    for i in range(30):
        frame=np.zeros((120,160,3),np.uint8)
        cv2.circle(frame,(10+4*i,60),12,(0,220,255),-1)
        writer.write(frame)
    writer.release()
    cap=cv2.VideoCapture(str(path))
    count=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        count+=1
    cap.release()
    print("Saved:",path,"decoded frames:",count)

if __name__=="__main__": main()
