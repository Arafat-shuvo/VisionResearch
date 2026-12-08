"""Forward diffusion: add Gaussian noise at selected timesteps."""
import torch

x0 = torch.rand(4, 1, 28, 28)
alpha_bar = torch.tensor([0.99, 0.8, 0.5, 0.1]).view(4, 1, 1, 1)
noise = torch.randn_like(x0)
xt = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise
print("clean/noisy shapes:", tuple(x0.shape), tuple(xt.shape))
print("noise levels (alpha_bar):", alpha_bar.flatten().tolist())
