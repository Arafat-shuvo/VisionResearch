# Research notes: Sections 01–04

## Experimental questions
1. How do uint8 and float32 image arithmetic differ in clipping, precision, and memory?
2. How do Gaussian, median, and bilateral filters behave under Gaussian and impulse noise?
3. How do Canny thresholds affect edge precision and recall when ground truth is available?
4. When does Otsu fail under non-uniform illumination, and does adaptive thresholding improve results?
5. How do ORB and SIFT compare in descriptor size, runtime, and robustness to scale and rotation?

## Reproducibility checklist
- Record image source/license, dimensions, bit depth, and channel order (OpenCV uses BGR).
- Keep original inputs unchanged and save derived images separately.
- Record library versions, parameters, hardware, and random seeds when relevant.
- Compare methods on identical inputs and report quantitative metrics when labels exist.
- Avoid claiming benchmark superiority from a single qualitative example.

## Suggested benchmark
Create a small, appropriately licensed set with controlled noise and geometric transformations. Measure feature repeatability, matching precision, runtime, and memory.
