# Project 2 — Semantic Image Segmentation

## Pipeline
1. Validate image-mask pairs and label IDs.
2. Split by source subject or scene where relevant.
3. Apply identical spatial transforms to images and masks.
4. Train U-Net or another segmentation architecture.
5. Report per-class Dice/IoU and qualitative overlays.

Use nearest-neighbor interpolation for categorical masks. Document empty-class metric conventions.
