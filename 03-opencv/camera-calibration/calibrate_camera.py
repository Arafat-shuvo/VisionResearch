"""Calibrate a pinhole camera from chessboard photographs.

Example:
python calibrate_camera.py --images 'calibration/*.jpg' --rows 6 --cols 9
rows/cols are INNER chessboard corners, not the number of squares.
"""
import argparse
import glob
from pathlib import Path
import cv2
import numpy as np

def calibrate(paths, rows, cols, square_size):
    pattern = (cols, rows)
    object_template = np.zeros((rows * cols, 3), np.float32)
    object_template[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    object_points, image_points, image_size = [], [], None
    for path in paths:
        image = cv2.imread(path)
        if image is None: continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY); image_size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            object_points.append(object_template); image_points.append(refined)
    if len(object_points) < 5: raise RuntimeError("Need at least 5 usable chessboard views.")
    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    return rms, matrix, distortion

def main():
    p = argparse.ArgumentParser(); p.add_argument("--images", required=True); p.add_argument("--rows", type=int, default=6)
    p.add_argument("--cols", type=int, default=9); p.add_argument("--square-size", type=float, default=1.0); p.add_argument("--output", default="camera_calibration.npz")
    a = p.parse_args(); paths = sorted(glob.glob(a.images))
    if not paths: raise FileNotFoundError(f"No images match {a.images}")
    rms, matrix, distortion = calibrate(paths, a.rows, a.cols, a.square_size)
    np.savez(a.output, camera_matrix=matrix, distortion_coefficients=distortion, rms=rms)
    print("RMS reprojection error:", rms); print("Camera matrix:\n", matrix); print("Distortion:", distortion.ravel())
    print("Saved calibration to", Path(a.output).resolve())

if __name__ == "__main__": main()
