"""Minimal generator/discriminator forward-pass demonstration."""
import torch
from torch import nn

generator = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 784), nn.Tanh())
discriminator = nn.Sequential(nn.Linear(784, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1), nn.Sigmoid())
noise = torch.randn(8, 64)
fake = generator(noise)
score = discriminator(fake)
print("generated batch:", tuple(fake.shape), "discriminator scores:", tuple(score.shape))
