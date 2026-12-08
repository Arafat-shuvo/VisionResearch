# 11 — Medical Image Analysis

Research-oriented workflows for medical images, with attention to modality-specific preprocessing, patient-level data splits and clinically responsible reporting.

## Topics
- Modalities: MRI, CT, X-ray, ultrasound and microscopy
- DICOM/NIfTI data access and metadata
- MRI intensity normalization, bias-field considerations and resampling
- 2D/3D segmentation, Dice/HD95 and lesion-wise evaluation
- Patient-independent validation, external testing and domain shift

## Demos
```bash
python 11-medical-image-analysis/intensity-normalization/demo.py
python 11-medical-image-analysis/volume-handling/demo.py
python 11-medical-image-analysis/medical-metrics/demo.py
python 11-medical-image-analysis/preprocessing/demo.py
```
NIfTI handling optionally uses nibabel. The other examples use NumPy/SciPy.

## Important
- Split by patient before slicing or patch extraction; never allow slices from one patient across train/test.
- Preserve voxel spacing, orientation, affine transforms and acquisition metadata.
- Resample images with continuous interpolation and masks with nearest-neighbor interpolation.
- Report per-patient metrics and external validation where possible.
- These examples are educational and are not validated for clinical use.
