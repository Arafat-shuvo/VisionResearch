# Utilities

This directory contains reusable helper functions and scripts shared across multiple computer-vision sections and projects.

## Suitable utilities

- Image and mask loading/validation.
- Reproducible random-seed setup.
- Metric calculation and aggregation.
- Visualization helpers.
- Bounding-box and coordinate conversions.
- Experiment configuration and logging.
- Checkpoint and result-management helpers.

## Development guidelines

- Keep utilities task-focused and reusable.
- Add docstrings, type hints where useful, and input validation.
- Avoid hidden global state and hard-coded local paths.
- Include unit tests for mathematical or data-processing behavior.
- Document dependencies and expected input/output formats.

Section-specific teaching examples should remain in their corresponding section folders; place code here only when it is genuinely shared.
