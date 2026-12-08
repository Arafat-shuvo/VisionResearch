import argparse
from pathlib import Path
import cv2

def main(path: Path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None: raise FileNotFoundError(f'Could not read image: {path}')
    print('shape:',image.shape,'dtype:',image.dtype,'BGR:',image[0,0].tolist())
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); out=Path('outputs/opencv'); out.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(out/'copy.png'),image); cv2.imwrite(str(out/'gray.png'),gray)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image',type=Path); a=p.parse_args(); main(a.image)
