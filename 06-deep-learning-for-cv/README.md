# 06 — Deep Learning for Computer Vision

Foundations for training neural networks on image data. PyTorch is optional and should be installed separately for your CPU/CUDA platform.

## Topics
- Perceptrons, MLPs, activations and logits
- Forward pass, loss functions, backpropagation and optimizers
- Training/validation loops, batching, checkpoints and reproducibility
- Regularization: weight decay, dropout, augmentation and early stopping
- Transfer learning: frozen backbone, fine-tuning and learning-rate groups

## Runnable examples
```bash
python 06-deep-learning-for-cv/backpropagation/demo.py
python 06-deep-learning-for-cv/mlp-classification/demo.py
python 06-deep-learning-for-cv/training-pipeline/demo.py
python 06-deep-learning-for-cv/regularization/demo.py
python 06-deep-learning-for-cv/transfer-learning/demo.py
```

The backpropagation example uses NumPy. Other examples require PyTorch; transfer learning uses torchvision. Install a compatible build from the official PyTorch selector before running them.

## Training protocol
- Keep a fixed, documented train/validation/test split.
- Normalize using training-set statistics only.
- Use `model.train()` for training and `model.eval()` plus `torch.no_grad()` for evaluation.
- Save model weights, optimizer state, epoch, config and random seed.
- Monitor validation metrics; do not tune against the test set.
- Compare against a simple baseline and report parameters, FLOPs and latency when relevant.
