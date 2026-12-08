"""A tiny convolutional autoencoder shape check."""
import torch
from torch import nn

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 8, 3, 2, 1), nn.ReLU(),
                                     nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose2d(8, 1, 4, 2, 1), nn.Sigmoid())
    def forward(self, x):
        return self.decoder(self.encoder(x))

x = torch.rand(4, 1, 28, 28)
y = Autoencoder()(x)
print("input:", tuple(x.shape), "reconstruction:", tuple(y.shape))
