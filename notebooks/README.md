# Notebooks

Use this directory for exploratory Jupyter notebooks that complement the Python implementations.

## Suggested organization

```text
notebooks/
├── 01-foundations/
├── 02-classical-cv/
├── 03-deep-learning/
├── 04-medical-imaging/
└── experiments/
```

## Notebook guidelines

- Keep notebooks focused on one concept or experiment.
- Explain the objective, dataset, preprocessing, and expected outputs.
- Set random seeds where appropriate.
- Avoid committing large datasets, model weights, or generated artifacts.
- Clear irrelevant outputs before committing.
- Move reusable logic into Python modules rather than duplicating it in notebooks.
- Record package versions and hardware for research experiments.

Notebooks are supplementary; core examples should remain runnable as Python scripts where practical.
