"""Project 3D camera-coordinate points into a pinhole image."""
import numpy as np

fx = fy = 800.0
cx, cy = 320.0, 240.0
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
points = np.array([[0, 0, 2], [0.5, 0.2, 3], [-0.4, 0.3, 4]], dtype=float)
projected = (K @ points.T).T
pixels = projected[:, :2] / projected[:, 2:3]
print("camera matrix:\n", K)
print("pixel coordinates:\n", np.round(pixels, 2))
