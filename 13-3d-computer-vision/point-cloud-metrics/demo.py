"""Compute nearest-neighbor Chamfer-style distance for small point sets."""
import numpy as np

def chamfer_distance(a, b):
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(distances.min(axis=1).mean() + distances.min(axis=0).mean())

rng = np.random.default_rng(2)
reference = rng.normal(size=(100, 3))
prediction = reference + rng.normal(scale=0.05, size=reference.shape)
print("symmetric Chamfer-style distance:", round(chamfer_distance(reference, prediction), 5))
