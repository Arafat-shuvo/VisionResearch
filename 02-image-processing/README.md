# 02 — Image Processing

Classical image processing operations implemented with OpenCV, NumPy, and scikit-image.

| Topic | Main ideas | Example |
|---|---|---|
| Representation | pixels, shape, dtype, channels | `image_representation.py` |
| Color spaces | RGB, BGR, HSV, Lab, grayscale | `color_spaces.py` |
| Filtering | mean, Gaussian, median, bilateral | `filtering.py` |
| Edge detection | Sobel, Laplacian, Canny | `edge_detection.py` |
| Thresholding | global, Otsu, adaptive | `thresholding.py` |
| Morphology | erosion, dilation, opening, closing | `morphology.py` |
| Transformation | resize, rotate, affine warp | `transformations.py` |
| Restoration | denoising and inpainting | `restoration.py` |

Run any script with an image path, e.g. `python filtering.py image.jpg`. If no path is supplied, scripts use a generated test image where practical.
