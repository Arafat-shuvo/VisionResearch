# Datasets

This directory contains dataset documentation, preparation notes, split manifests, and lightweight metadata for computer-vision experiments.

## Recommended organization

```text
datasets/
├── README.md
├── dataset_cards/
├── manifests/
├── metadata/
└── scripts/
```

## Dataset card checklist

For every dataset, document:
- Official name, source URL, version, and access date.
- License, terms of use, and citation.
- Task, modalities, classes, and annotation format.
- Number of subjects/patients, images, videos, or volumes.
- Inclusion/exclusion criteria and known limitations.
- Preprocessing and normalization steps.
- Train/validation/test split policy.

## Important practices

- Do not commit private, restricted, or licensed raw datasets.
- Keep large files out of Git unless the license and repository policy explicitly permit it.
- For medical imaging, split by patient before generating slices or patches.
- Keep test data isolated from training and model selection.
- Store split manifests with stable sample identifiers, not sensitive personal information.

Dataset-specific scripts and cards should live in clearly named subfolders. This repository does not redistribute third-party datasets.
