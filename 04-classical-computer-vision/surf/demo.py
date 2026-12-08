import cv2

def main():
    print('OpenCV:',cv2.__version__); module=getattr(cv2,'xfeatures2d',None)
    if module is not None and hasattr(module,'SURF_create'):
        try: print('SURF available:',type(module.SURF_create()).__name__)
        except cv2.error as exc: print('SURF API exists but is disabled:',exc)
    else: print('SURF unavailable; use cv2.SIFT_create() or cv2.ORB_create().')
if __name__=='__main__': main()
