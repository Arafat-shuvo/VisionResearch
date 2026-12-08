"""ORB matching with Hamming distance and Lowe-style ratio filtering."""
import argparse
import cv2

def main():
    p=argparse.ArgumentParser(); p.add_argument("image_a"); p.add_argument("image_b"); a=p.parse_args()
    first,second=cv2.imread(a.image_a),cv2.imread(a.image_b)
    if first is None or second is None: raise FileNotFoundError("Could not read both images.")
    orb=cv2.ORB_create(nfeatures=1500)
    kp1,d1=orb.detectAndCompute(cv2.cvtColor(first,cv2.COLOR_BGR2GRAY),None)
    kp2,d2=orb.detectAndCompute(cv2.cvtColor(second,cv2.COLOR_BGR2GRAY),None)
    if d1 is None or d2 is None: raise RuntimeError("No descriptors found.")
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d2,k=2)
    good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<0.75*n.distance]
    print("keypoints:",len(kp1),len(kp2),"good matches:",len(good))
    result=cv2.drawMatches(first,kp1,second,kp2,good,None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imshow("ORB matches",result); cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__": main()
