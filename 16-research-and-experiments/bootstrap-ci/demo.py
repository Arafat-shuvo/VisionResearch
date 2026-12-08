"""Percentile bootstrap confidence interval for the mean."""
import numpy as np

rng = np.random.default_rng(10)
observations = np.array([0.81, 0.84, 0.83, 0.86, 0.82, 0.85, 0.84, 0.87])
samples = rng.choice(observations, size=(10000, len(observations)), replace=True)
means = samples.mean(axis=1)
low, high = np.quantile(means, [0.025, 0.975])
print(f"mean={observations.mean():.4f}")
print(f"95% percentile bootstrap CI=[{low:.4f}, {high:.4f}]")
print("Interpretation depends on the sampling unit and study design.")
