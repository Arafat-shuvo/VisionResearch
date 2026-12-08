# 09 — Image Segmentation

Image segmentation assigns a semantic class or instance identity to pixels/voxels.

## Topics
- Semantic, instance and panoptic segmentation
- Binary/multiclass masks, logits, softmax and argmax
- Dice, IoU/Jaccard, precision, recall and boundary-aware evaluation
- Encoder-decoder networks, U-Net skip connections and augmentation
- Classical thresholding and watershed as baselines

## Demos
```bash
python 09-image-segmentation/metrics/demo.py
python 09-image-segmentation/thresholding/demo.py
python 09-image-segmentation/watershed/demo.py
python 09-image-segmentation/unet/demo.py
python 09-image-segmentation/augmentation/demo.py
```
The first three use NumPy/OpenCV; U-Net and augmentation examples require PyTorch.

## Evaluation notes
- Compute metrics per case and report macro averages; state empty-mask handling.
- Do not treat pixels as independent samples for confidence intervals.
- For medical data, split by patient (and preferably institution for external validation).
- Preserve original masks; use nearest-neighbor interpolation for categorical labels.
- Report class-wise Dice/IoU, foreground prevalence and failure cases.
