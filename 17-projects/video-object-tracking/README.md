# Project 5 — Video Object Tracking

## Pipeline
1. Decode frames and preserve timestamps.
2. Run an object detector on selected frames.
3. Associate detections across frames using IoU, motion, or appearance.
4. Track identities and handle missed detections.
5. Evaluate with an appropriate tracking benchmark and inspect ID switches.

Document frame rate, detector threshold, association strategy, and sequence-level split.
