"""Transfer-learning setup template using a pretrained ResNet-18 (torchvision required)."""
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

def main():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 3)  # replace with the number of target classes
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3)
    print(model.__class__.__name__, "trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("Preprocessing:", weights.transforms())
    print("Classifier optimizer ready:", type(optimizer).__name__)
    print("Next: train the new head, then selectively unfreeze backbone layers.")

if __name__ == "__main__":
    main()
