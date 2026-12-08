# 10 — Vision Transformers (ViT)

Vision Transformers apply transformer self-attention to sequences of image patches.

## Topics
- Patchifying images and linear patch embeddings
- Class token and positional embeddings
- Multi-head self-attention and feed-forward blocks
- Transformer encoder, classification head and attention visualization
- Hybrid CNN-transformer designs

## Demos (PyTorch)
```bash
python 10-vision-transformers/patch-embedding/demo.py
python 10-vision-transformers/self-attention/demo.py
python 10-vision-transformers/vit-classifier/demo.py
python 10-vision-transformers/positional-encoding/demo.py
```
These are compact educational implementations, not pretrained ViT checkpoints. Install PyTorch separately.

## Research considerations
- Compare CNN and ViT under equivalent data and compute budgets.
- Report image resolution, patch size, token count, pretraining source and fine-tuning protocol.
- Attention maps are not automatically faithful explanations.
- Small datasets often benefit from pretrained weights and strong regularization.
