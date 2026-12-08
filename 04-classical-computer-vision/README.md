# 04 — Classical Computer Vision

Feature engineering and classical methods for visual recognition and segmentation.

| Method | Concept | Implementation |
|---|---|---|
| Harris corner | Second-moment matrix and corner response | harris_corner.py |
| SIFT | Scale-space extrema and local descriptors | sift.py |
| SURF | Integral images and Hessian-based features | See surf/README.md |
| HOG | Histograms of oriented gradients | hog.py |
| Haar cascade | Boosted cascade of Haar-like features | haar_face_detection.py |
| Segmentation | Otsu thresholding and watershed | classical_segmentation.py |

SURF availability and licensing vary across OpenCV distributions. SIFT and ORB are practical alternatives in standard OpenCV builds. Classical methods remain useful baselines for low-data settings, embedded systems, and interpretable feature pipelines.
