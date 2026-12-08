"""Create and inspect a synthetic 3D point cloud."""
import numpy as np

rng = np.random.default_rng(7)
points = rng.normal(size=(1000, 3))
center = points.mean(axis=0)
minimum, maximum = points.min(axis=0), points.max(axis=0)
print("points:", points.shape)
print("centroid:", np.round(center, 3))
print("axis-aligned bounds:", np.round(minimum, 3), np.round(maximum, 3))
