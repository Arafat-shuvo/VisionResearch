"""Map 3D points to integer voxel coordinates."""
import numpy as np

rng = np.random.default_rng(4)
points = rng.uniform(-1, 1, size=(500, 3))
voxel_size = 0.2
voxel_indices = np.floor((points - points.min(axis=0)) / voxel_size).astype(int)
unique_voxels = np.unique(voxel_indices, axis=0)
print("input points:", len(points))
print("occupied voxels:", len(unique_voxels))
print("first voxel indices:\n", unique_voxels[:10])
