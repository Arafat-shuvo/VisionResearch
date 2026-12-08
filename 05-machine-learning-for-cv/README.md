# 05 — Machine Learning for Computer Vision

Classical machine-learning workflows for image classification and visual feature analysis.

## Topics
- **Feature extraction:** color histograms, HOG, local descriptors and feature scaling.
- **Dimensionality reduction:** PCA for compact representations and visualization.
- **Classification:** k-NN, SVM, logistic regression, random forests and model selection.
- **Clustering:** K-Means for exploratory grouping; clusters are not ground-truth labels.
- **Evaluation:** stratified splits, confusion matrix, precision, recall, macro-F1 and ROC-AUC.

## Runnable examples
Run from the repository root:

```bash
python 05-machine-learning-for-cv/feature-extraction/demo.py
python 05-machine-learning-for-cv/dimensionality-reduction/demo.py
python 05-machine-learning-for-cv/classification/demo.py
python 05-machine-learning-for-cv/clustering/demo.py
python 05-machine-learning-for-cv/model-evaluation/demo.py
```

Examples use generated or scikit-learn toy data. They demonstrate workflows, not benchmark performance.

## Research checklist
1. Split by subject/patient when images from the same person can be correlated.
2. Fit scalers, PCA and feature selection on training data only (prefer a Pipeline).
3. Use stratification for imbalanced classification and report macro-F1.
4. Tune hyperparameters on validation folds; reserve the test set for final evaluation.
5. Report class-wise metrics, confidence intervals where feasible, and limitations.

Dependencies: NumPy, Matplotlib and scikit-learn (included in the core requirements).
