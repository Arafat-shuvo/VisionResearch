"""Randomly mask image patches represented as tokens."""
import torch

batch, patches, dim = 2, 196, 128
tokens = torch.randn(batch, patches, dim)
mask_ratio = 0.75
mask = torch.rand(batch, patches) < mask_ratio
masked_tokens = tokens.masked_fill(mask.unsqueeze(-1), 0)
print("tokens:", tuple(tokens.shape))
print("masked fraction:", round(mask.float().mean().item(), 3))
print("masked tokens:", tuple(masked_tokens.shape))
