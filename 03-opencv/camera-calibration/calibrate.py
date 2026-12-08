import argparse
from pathlib import Path
import cv2, numpy as np

def main(folder: Path, cols: int, rows: int, square: float):
    pattern=(cols,rows); obj=np.zeros((rows*cols,3),np.float32); obj[:,:2]=np.mgrid[0:cols,0:rows].T.reshape(-1,2)*square
    objects=[]; images=[]; size=None
    for path in sorted(folder.glob('*')):
        image=cv2.imread(str(path))
        if image is None: continue
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); size=(gray.shape[1],gray.shape[0]); found,corners=cv2.findChessboardCorners(gray,pattern)
        if found:
            refined=cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.001)); objects.append(obj); images.append(refined)
    if len(objects)<3: raise RuntimeError('Need at least 3 valid checkerboard views; 10+ varied views are recommended.')
    error,K,dist,_,_=cv2.calibrateCamera(objects,images,size,None,None)
    print('valid views:',len(objects),'RMS reprojection error:',error,'\nK:\n',K,'\ndistortion:',dist.ravel())
    np.savez('camera-calibration.npz',camera_matrix=K,distortion=dist)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('folder',type=Path); p.add_argument('--cols',type=int,default=9); p.add_argument('--rows',type=int,default=6); p.add_argument('--square',type=float,default=1.0); a=p.parse_args(); main(a.folder,a.cols,a.rows,a.square)
