"""Aggregate metrics from repeated runs."""
import numpy as np

scores = np.array([0.891, 0.897, 0.884, 0.902, 0.895])
print(f"runs: {len(scores)}")
print(f"mean: {scores.mean():.4f}")
print(f"standard deviation: {scores.std(ddof=1):.4f}")
print(f"min/max: {scores.min():.4f}/{scores.max():.4f}")
