# Sections 01–04: Learning and Research Notes

## Recommended progression
1. Python foundations: arrays, vectorization, visualization and image I/O.
2. Image processing: color models, filtering, gradients, morphology, geometry and restoration.
3. OpenCV: image/video I/O, calibration, local features, matching and optical flow.
4. Classical CV: corners, descriptors, HOG, cascades and segmentation.

## Research practice
- Keep original inputs immutable; write derived outputs to an ignored output directory.
- Record image dimensions, channel order, dtype, intensity range and transform parameters.
- Fix random seeds for synthetic experiments.
- Compare methods on identical inputs and report runtime plus task-appropriate metrics.
- For segmentation, use Dice/IoU with ground-truth masks; for denoising, use PSNR/SSIM only when a clean reference exists.
- Never report synthetic demonstrations as benchmark results.

## Environment
Install dependencies from the repository root. OpenCV examples requiring data accept image/video paths as command-line arguments; synthetic demos need no external dataset.
