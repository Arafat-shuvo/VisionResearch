"""MobileNet-style depthwise-separable convolution shape check."""
import torch
from torch import nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise=nn.Conv2d(in_channels,in_channels,3,stride,1,groups=in_channels,bias=False)
        self.pointwise=nn.Conv2d(in_channels,out_channels,1,bias=False)
        self.bn=nn.BatchNorm2d(out_channels)
        self.act=nn.ReLU6(inplace=True)
    def forward(self,x): return self.act(self.bn(self.pointwise(self.depthwise(x))))

def main():
    x=torch.randn(1,3,224,224)
    model=nn.Sequential(DepthwiseSeparableConv(3,32,2),DepthwiseSeparableConv(32,64,2))
    y=model(x)
    print("MobileNet-style output:",tuple(y.shape))
    print("Parameters:",sum(p.numel() for p in model.parameters()))

if __name__=="__main__": main()
