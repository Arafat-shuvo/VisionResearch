"""LeNet-style CNN shape check."""
import torch
from torch import nn

class LeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(16 * 4 * 4, 120),
            nn.Tanh(), nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, num_classes))
    def forward(self, x): return self.classifier(self.features(x))

def main():
    model = LeNet()
    y = model(torch.randn(2, 1, 32, 32))
    print("LeNet output:", tuple(y.shape), "parameters:", sum(p.numel() for p in model.parameters()))

if __name__ == "__main__": main()
