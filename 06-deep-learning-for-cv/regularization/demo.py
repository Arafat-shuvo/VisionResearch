"""Show dropout and weight decay in a PyTorch model (requires PyTorch)."""
import torch
from torch import nn

def main():
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Dropout(p=.35),
                          nn.Linear(64, 10))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x, y = torch.randn(16, 32), torch.randint(0, 10, (16,))
    model.train()
    loss = nn.CrossEntropyLoss()(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("One regularized training step; loss:", round(loss.item(), 4))
    model.eval()
    with torch.no_grad():
        print("Evaluation logits shape:", tuple(model(x).shape))
    print("Dropout is disabled automatically in eval() mode.")

if __name__ == "__main__":
    main()
