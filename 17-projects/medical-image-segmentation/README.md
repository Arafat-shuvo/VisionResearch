# Project 4 — Medical Image Segmentation

## Pipeline
1. Inspect modality, orientation, affine, spacing, and label definitions.
2. Split at patient level before patch extraction.
3. Normalize using training-set statistics or a documented per-volume policy.
4. Train a 2D/2.5D/3D segmentation model.
5. Report Dice, HD95, sensitivity, and per-region results with uncertainty.

Keep preprocessing consistent, preserve physical spacing, and seek external validation. Research metrics alone do not establish clinical safety or utility.
