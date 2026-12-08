# Pretrained Models

This directory is reserved for model checkpoints and metadata used by computer-vision experiments.

## What belongs here

- Model configuration files.
- Checkpoint metadata and provenance records.
- Small weights only when redistribution is permitted.
- Download instructions for externally hosted checkpoints.

## What to record

For each model, document:
- Architecture and model variant.
- Original paper and official source.
- Training dataset and checkpoint version.
- License and redistribution conditions.
- Input resolution, normalization, and label mapping.
- Expected framework and version.

## Storage policy

Large checkpoint files should generally be hosted externally or managed with Git LFS when appropriate. Do not commit weights without checking their license. Never include private or access-controlled model files.

This directory may remain empty until a project requires a specific checkpoint.
