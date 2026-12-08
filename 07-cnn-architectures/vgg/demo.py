"""Compact VGG-style network shape check."""
import torch
from torch import nn

class VGGSmall(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        layers=[]; channels=3
        for width in (32, 64, 128):
            layers += [nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(inplace=True),
                       nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            channels=width
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))
    def forward(self,x): return self.head(self.features(x))

def main():
    model=VGGSmall()
    print("VGG-style output:", tuple(model(torch.randn(2,3,128,128)).shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))

if __name__=="__main__": main()
