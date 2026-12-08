import argparse
from pathlib import Path
import cv2

def main(first: Path, second: Path):
    a=cv2.imread(str(first),0); b=cv2.imread(str(second),0)
    if a is None or b is None: raise FileNotFoundError('Could not read one or both images.')
    orb=cv2.ORB_create(nfeatures=1500); kp1,d1=orb.detectAndCompute(a,None); kp2,d2=orb.detectAndCompute(b,None)
    if d1 is None or d2 is None: raise RuntimeError('No descriptors found.')
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d2,k=2); good=[m for m,n in pairs if m.distance<.75*n.distance]
    result=cv2.drawMatches(a,kp1,b,kp2,good,None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS); cv2.imwrite('feature-matches.png',result)
    print('keypoints:',len(kp1),len(kp2),'ratio-test matches:',len(good))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image1',type=Path); p.add_argument('image2',type=Path); a=p.parse_args(); main(a.image1,a.image2)
