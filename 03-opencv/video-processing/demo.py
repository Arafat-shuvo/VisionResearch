import argparse
from pathlib import Path
import cv2

def main(path: Path):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise FileNotFoundError(f'Cannot open video: {path}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0; w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out=Path('outputs/opencv'); out.mkdir(parents=True,exist_ok=True); writer=cv2.VideoWriter(str(out/'grayscale.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h),False)
    count=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            writer.write(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)); count+=1
    finally: cap.release(); writer.release()
    print('Processed frames:',count)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('video',type=Path); a=p.parse_args(); main(a.video)
