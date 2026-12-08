"""Residual block and small ResNet shape check."""
import torch
from torch import nn

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels,out_channels,3,stride,1,bias=False)
        self.bn1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels,out_channels,3,1,1,bias=False)
        self.bn2=nn.BatchNorm2d(out_channels)
        self.skip=(nn.Identity() if stride==1 and in_channels==out_channels else
                   nn.Sequential(nn.Conv2d(in_channels,out_channels,1,stride,bias=False),
                                 nn.BatchNorm2d(out_channels)))
        self.relu=nn.ReLU(inplace=True)
    def forward(self,x):
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))+self.skip(x))

class TinyResNet(nn.Module):
    def __init__(self,num_classes=10):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,32,3,1,1),BasicBlock(32,32),
            BasicBlock(32,64,2),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,num_classes))
    def forward(self,x): return self.net(x)

def main():
    model=TinyResNet()
    print("ResNet output:",tuple(model(torch.randn(2,3,64,64)).shape))

if __name__=="__main__": main()
