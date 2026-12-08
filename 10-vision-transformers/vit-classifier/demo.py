"""Minimal Vision Transformer classifier for image tensors (requires PyTorch)."""
import torch
from torch import nn

class TinyViT(nn.Module):
    def __init__(self,image_size=128,patch=16,classes=5,dim=128,heads=4,depth=2):
        super().__init__()
        self.patch=nn.Conv2d(3,dim,patch,stride=patch)
        n=(image_size//patch)**2
        self.cls=nn.Parameter(torch.zeros(1,1,dim))
        self.pos=nn.Parameter(torch.randn(1,n+1,dim)*.02)
        layer=nn.TransformerEncoderLayer(d_model=dim,nhead=heads,batch_first=True,
                                         dim_feedforward=dim*4,activation="gelu")
        self.encoder=nn.TransformerEncoder(layer,num_layers=depth)
        self.norm=nn.LayerNorm(dim); self.head=nn.Linear(dim,classes)
    def forward(self,x):
        t=self.patch(x).flatten(2).transpose(1,2)
        cls=self.cls.expand(x.size(0),-1,-1)
        t=torch.cat([cls,t],1)+self.pos
        return self.head(self.norm(self.encoder(t)[:,0]))

def main():
    model=TinyViT()
    x=torch.randn(2,3,128,128)
    print("Logits:",tuple(model(x).shape),"parameters:",sum(p.numel() for p in model.parameters()))

if __name__=="__main__": main()
