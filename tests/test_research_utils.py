import numpy as np

def test_bootstrap_sample_mean_is_finite():
    rng = np.random.default_rng(1)
    values = np.array([0.7, 0.8, 0.9])
    samples = rng.choice(values, size=(100, len(values)), replace=True)
    assert np.isfinite(samples.mean(axis=1)).all()

def test_metric_aggregation():
    scores = np.array([0.8, 0.9, 1.0])
    assert np.isclose(scores.mean(), 0.9)
