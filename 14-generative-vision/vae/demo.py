"""VAE reparameterization and loss demonstration."""
import torch
from torch.nn import functional as F

batch, latent_dim = 8, 16
mu = torch.randn(batch, latent_dim)
logvar = torch.randn(batch, latent_dim).clamp(-4, 4)
std = torch.exp(0.5 * logvar)
z = mu + std * torch.randn_like(std)
reconstruction = torch.sigmoid(torch.randn(batch, 1, 28, 28))
target = torch.rand_like(reconstruction)
recon_loss = F.binary_cross_entropy(reconstruction, target, reduction="sum")
kl = -0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp())
print("latent:", tuple(z.shape), "reconstruction loss:", recon_loss.item(), "KL:", kl.item())
