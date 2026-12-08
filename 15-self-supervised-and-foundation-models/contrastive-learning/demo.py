"""A small NT-Xent-style contrastive loss example."""
import torch
from torch.nn import functional as F

def nt_xent(z1, z2, temperature=0.2):
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = z @ z.T / temperature
    logits.fill_diagonal_(-1e9)
    n = z1.shape[0]
    labels = torch.cat([torch.arange(n, 2*n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(logits, labels)

a, b = torch.randn(16, 64), torch.randn(16, 64)
print("contrastive loss:", float(nt_xent(a, b)))
