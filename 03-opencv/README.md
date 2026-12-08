# 03 — OpenCV

Hands-on OpenCV examples for image/video I/O, calibration, local features, matching, and motion estimation.

## Setup
```bash
pip install opencv-python
```

## Examples
- `image-reading/read_image.py IMAGE`
- `video-processing/video_info.py VIDEO`
- `camera-calibration/calibrate_camera.py --help`
- `feature-detection/detect_features.py IMAGE`
- `feature-matching/match_features.py IMAGE_A IMAGE_B`
- `optical-flow/lucas_kanade.py VIDEO`

Camera calibration requires multiple chessboard images captured at different orientations. Video examples require a local video or camera device.
