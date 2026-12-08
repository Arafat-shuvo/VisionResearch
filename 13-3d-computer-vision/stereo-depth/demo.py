"""Illustrate depth from rectified stereo disparity."""
import numpy as np

focal_length_px = 700.0
baseline_m = 0.12
disparity_px = np.array([2.0, 5.0, 10.0, 20.0])
depth_m = focal_length_px * baseline_m / disparity_px
for d, z in zip(disparity_px, depth_m):
    print(f"disparity={d:4.1f}px -> depth={z:6.2f}m")
print("Assumes rectified cameras and positive, valid disparity.")
