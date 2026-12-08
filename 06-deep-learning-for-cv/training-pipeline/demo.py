"""Minimal reproducible PyTorch training/validation pipeline on synthetic data."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

def main():
    torch.manual_seed(11)
    x = torch.randn(1200, 20)
    y = ((x[:, 0] - x[:, 1] + .5 * x[:, 2]) > 0).long()
    dataset = TensorDataset(x, y)
    train_set, val_set = random_split(dataset, [960, 240], generator=torch.Generator().manual_seed(11))
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=128)
    model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, 6):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                correct += (model(xb).argmax(1) == yb).sum().item()
                total += yb.numel()
        print(f"epoch={epoch} validation_accuracy={correct/total:.3f}")
    torch.save({"model": model.state_dict(), "epoch": epoch, "seed": 11}, "pipeline_checkpoint.pt")

if __name__ == "__main__":
    main()
