"""Load a pretrained ResNet-18 backbone with torchvision."""
try:
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.eval()
    print("Loaded ResNet-18 with ImageNet pretrained weights.")
    print("Classifier input features:", model.fc.in_features)
except Exception as exc:
    print("Could not load pretrained model:", exc)
    print("Check PyTorch/torchvision compatibility and network access.")
