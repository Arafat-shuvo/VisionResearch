"""Sparse Lucas–Kanade optical flow on a video."""
import argparse
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument("video"); a=p.parse_args()
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise FileNotFoundError(a.video)
    ok,frame=cap.read()
    if not ok: raise RuntimeError("No readable frames in video.")
    old_gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    points=cv2.goodFeaturesToTrack(old_gray,maxCorners=200,qualityLevel=0.3,minDistance=7,blockSize=7)
    if points is None: raise RuntimeError("No trackable corners found.")
    trail=np.zeros_like(frame)
    while True:
        ok,frame=cap.read()
        if not ok: break
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        new,status,_=cv2.calcOpticalFlowPyrLK(old_gray,gray,points,None)
        if new is None: break
        good_new=new[status.ravel()==1]; good_old=points[status.ravel()==1]
        for current,previous in zip(good_new,good_old):
            x1,y1=current.ravel().astype(int); x0,y0=previous.ravel().astype(int)
            cv2.line(trail,(x0,y0),(x1,y1),(0,255,0),2); cv2.circle(frame,(x1,y1),3,(0,0,255),-1)
        cv2.imshow("Lucas-Kanade sparse flow",cv2.add(frame,trail))
        if cv2.waitKey(20)&0xFF==ord("q"): break
        old_gray=gray; points=good_new.reshape(-1,1,2)
        if len(points)<5:
            points=cv2.goodFeaturesToTrack(old_gray,maxCorners=200,qualityLevel=0.3,minDistance=7,blockSize=7)
            if points is None: break
    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__": main()
