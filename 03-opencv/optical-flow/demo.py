import argparse
from pathlib import Path
import cv2, numpy as np

def main(path: Path):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise FileNotFoundError(path)
    ok,p=cap.read(); ok2,n=cap.read(); cap.release()
    if not ok or not ok2: raise RuntimeError('Video must contain at least two readable frames.')
    prev=cv2.cvtColor(p,cv2.COLOR_BGR2GRAY); nxt=cv2.cvtColor(n,cv2.COLOR_BGR2GRAY)
    flow=cv2.calcOpticalFlowFarneback(prev,nxt,None,.5,3,15,3,5,1.2,0); mag,ang=cv2.cartToPolar(flow[...,0],flow[...,1])
    hsv=np.zeros_like(p); hsv[...,0]=(ang*180/np.pi/2).astype(np.uint8); hsv[...,1]=255; hsv[...,2]=cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX)
    cv2.imwrite('dense-optical-flow.png',cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)); print('Mean flow magnitude:',float(mag.mean()))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('video',type=Path); a=p.parse_args(); main(a.video)
