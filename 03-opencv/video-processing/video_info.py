"""Inspect and optionally preview a video."""
import argparse
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("video"); p.add_argument("--preview", action="store_true"); a = p.parse_args()
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise FileNotFoundError(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS); frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print({"width": w, "height": h, "fps": fps, "frames": frames, "duration_seconds": frames / fps if fps > 0 else None})
    if a.preview:
        while True:
            ok, frame = cap.read()
            if not ok: break
            cv2.imshow("Video", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__": main()
