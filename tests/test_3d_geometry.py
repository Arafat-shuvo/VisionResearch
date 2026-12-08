import numpy as np

def test_pinhole_projection_center():
    K = np.array([[100., 0, 50], [0, 100., 40], [0, 0, 1]])
    point = np.array([0., 0., 2.])
    pixel = K @ point
    pixel = pixel[:2] / pixel[2]
    assert np.allclose(pixel, [50, 40])

def test_voxel_indices_are_integer():
    points = np.array([[0., 0., 0.], [0.5, 0.5, 0.5]])
    indices = np.floor(points / 0.1).astype(int)
    assert np.issubdtype(indices.dtype, np.integer)
