"""Harris corner detection."""
import argparse
import cv2

def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--threshold",type=float,default=0.01); a=p.parse_args()
    image=cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    response=cv2.cornerHarris(gray.astype("float32"),2,3,0.04)
    output=image.copy(); output[response>a.threshold*response.max()]=(0,0,255)
    print("Corner response pixels:",int((response>a.threshold*response.max()).sum()))
    cv2.imshow("Harris corners",output); cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__": main()
