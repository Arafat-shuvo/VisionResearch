"""SIFT keypoint and descriptor extraction."""
import argparse
import cv2

def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--max-features",type=int,default=0); a=p.parse_args()
    image=cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    if not hasattr(cv2,"SIFT_create"): raise RuntimeError("SIFT unavailable; install a recent opencv-python build.")
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    keypoints,descriptors=cv2.SIFT_create(nfeatures=a.max_features).detectAndCompute(gray,None)
    print("keypoints:",len(keypoints),"descriptor shape:",None if descriptors is None else descriptors.shape)
    result=cv2.drawKeypoints(image,keypoints,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imshow("SIFT",result); cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__": main()
