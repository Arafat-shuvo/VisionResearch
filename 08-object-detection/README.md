# 08 — Object Detection

Object detection predicts both **what** an object is and **where** it appears, usually as a class label and bounding box.

## Topics
- Bounding-box formats: `xyxy`, `xywh`, normalized coordinates and clipping.
- Anchor boxes, IoU and matching ground-truth boxes to candidate priors.
- YOLO-style single-stage detection and grid-based prediction decoding.
- SSD and Faster R-CNN: single-stage versus two-stage detector concepts.
- Non-maximum suppression (NMS), precision-recall curves and mean Average Precision (mAP).

## Runnable examples
```bash
python 08-object-detection/anchors-iou/demo.py
python 08-object-detection/yolo/demo.py
python 08-object-detection/ssd/demo.py
python 08-object-detection/faster-rcnn/demo.py
python 08-object-detection/evaluation-nms/demo.py
```

These NumPy-based examples demonstrate geometry and post-processing only; they do not train a detector or produce real-world detection accuracy. Real model training/inference requires a labeled dataset and a detector framework such as torchvision or Ultralytics.

## Evaluation protocol
- Use consistent box conventions and document coordinate units.
- Match predictions to ground truth at a stated IoU threshold.
- Count duplicate detections as false positives after one-to-one matching.
- Report AP per class and mAP at clearly stated thresholds (e.g. AP50 and AP50:95).
- Include inference resolution, confidence threshold, NMS IoU threshold, hardware and latency.
- Split datasets by video, scene or subject when near-duplicate frames/images exist.

## Dataset annotation
Keep category IDs consistent and document whether coordinates are pixel or normalized values. COCO JSON and YOLO text annotations use different schemas; do not mix them silently.
