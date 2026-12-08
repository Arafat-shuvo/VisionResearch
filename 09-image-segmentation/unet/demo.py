"""Small U-Net-like encoder-decoder shape check (requires PyTorch)."""
import torch
from torch import nn

class DoubleConv(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),
            nn.BatchNorm2d(cout),nn.ReLU(inplace=True),
            nn.Conv2d(cout,cout,3,padding=1,bias=False),
            nn.BatchNorm2d(cout),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class TinyUNet(nn.Module):
    def __init__(self,in_channels=1,num_classes=2):
        super().__init__()
        self.enc1=DoubleConv(in_channels,32); self.pool=nn.MaxPool2d(2)
        self.enc2=DoubleConv(32,64); self.bridge=DoubleConv(64,128)
        self.up2=nn.ConvTranspose2d(128,64,2,2); self.dec2=DoubleConv(128,64)
        self.up1=nn.ConvTranspose2d(64,32,2,2); self.dec1=DoubleConv(64,32)
        self.out=nn.Conv2d(32,num_classes,1)
    def forward(self,x):
        e1=self.enc1(x); e2=self.enc2(self.pool(e1)); b=self.bridge(self.pool(e2))
        d2=self.dec2(torch.cat([self.up2(b),e2],1))
        d1=self.dec1(torch.cat([self.up1(d2),e1],1))
        return self.out(d1)

def main():
    model=TinyUNet()
    x=torch.randn(2,1,128,128)
    print("Input:",tuple(x.shape),"logits:",tuple(model(x).shape))
    print("Parameters:",sum(p.numel() for p in model.parameters()))

if __name__=="__main__": main()
