import argparse
from pathlib import Path
import cv2

def main(path: Path):
    image=cv2.imread(str(path),0)
    if image is None: raise FileNotFoundError(path)
    if not hasattr(cv2,'SIFT_create'): raise RuntimeError('SIFT is unavailable in this OpenCV build.')
    sift=cv2.SIFT_create(); keypoints,desc=sift.detectAndCompute(image,None); out=cv2.drawKeypoints(image,keypoints,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imwrite('sift-keypoints.png',out); print('keypoints:',len(keypoints),'descriptor shape:',None if desc is None else desc.shape)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image',type=Path); a=p.parse_args(); main(a.image)
