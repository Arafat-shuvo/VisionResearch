"""Dense connectivity block shape check."""
import torch
from torch import nn

class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        self.layer=nn.Sequential(nn.BatchNorm2d(in_channels),nn.ReLU(inplace=True),
            nn.Conv2d(in_channels,growth_rate,3,padding=1,bias=False))
    def forward(self,x): return torch.cat([x,self.layer(x)],dim=1)

def main():
    x=torch.randn(2,24,32,32)
    block=DenseLayer(24,12)
    y=block(x)
    print("Input channels:",x.shape[1],"output channels:",y.shape[1],"shape:",tuple(y.shape))

if __name__=="__main__": main()
