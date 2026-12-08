# 12 — Video Computer Vision

Video is a time-ordered sequence of frames. This section covers decoding, temporal sampling, motion estimation and object tracking primitives.

## Topics
- Video I/O, frame rate, timestamps and codec considerations
- Frame sampling and clip construction
- Dense optical flow and motion visualization
- Object tracking concepts and detection association
- Temporal consistency and video-level evaluation

## Demos
```bash
python 12-video-computer-vision/video-io/demo.py
python 12-video-computer-vision/frame-sampling/demo.py
python 12-video-computer-vision/optical-flow/demo.py
python 12-video-computer-vision/tracking/demo.py
```
OpenCV is required. Video I/O creates a small synthetic clip; optical-flow demo uses synthetic frames.

## Research checklist
- Keep clips from the same source/video in one split to avoid leakage.
- Record FPS, resolution, codec, frame sampling strategy and clip length.
- Evaluate at video/sequence level when the task is temporal.
- Report tracking metrics (e.g. HOTA, IDF1, MOTA) and detection metrics separately.
