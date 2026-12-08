"""Read, inspect, and optionally save an image using OpenCV."""
import argparse
from pathlib import Path
import cv2

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("image",help="Input image path")
    parser.add_argument("--save",default="",help="Optional output path")
    args=parser.parse_args()
    image=cv2.imread(args.image,cv2.IMREAD_UNCHANGED)
    if image is None: raise FileNotFoundError(f"Unable to read image: {args.image}")
    channels=1 if image.ndim==2 else image.shape[2]
    print({"height":image.shape[0],"width":image.shape[1],"channels":channels,"dtype":str(image.dtype),"bytes":image.nbytes})
    if args.save:
        if not cv2.imwrite(args.save,image): raise OSError(f"Unable to write: {args.save}")
        print("Saved:",Path(args.save).resolve())
    cv2.imshow("Image — press any key to close",image)
    cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__": main()
