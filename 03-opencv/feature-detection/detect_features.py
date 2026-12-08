"""Detect ORB keypoints and draw their descriptors."""
import argparse
import cv2

def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--max-features", type=int, default=1000); a = p.parse_args()
    image = cv2.imread(a.image)
    if image is None: raise FileNotFoundError(a.image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=a.max_features)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    print(f"keypoints={len(keypoints)}, descriptor_shape={None if descriptors is None else descriptors.shape}")
    output = cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imshow("ORB keypoints", output); cv2.waitKey(0); cv2.destroyAllWindows()

if __name__ == "__main__": main()
