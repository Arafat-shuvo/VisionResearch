"""Normalize feature vectors and compute cosine similarity."""
import torch
from torch.nn.functional import normalize

features = torch.randn(5, 128)
embeddings = normalize(features, dim=1)
similarity = embeddings @ embeddings.T
print("embedding shape:", tuple(embeddings.shape))
print("cosine similarity matrix:\n", similarity.round(decimals=3))
