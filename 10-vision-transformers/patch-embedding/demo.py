"""Convert an image batch into non-overlapping patch tokens."""
import torch
from torch import nn

class PatchEmbedding(nn.Module):
    def __init__(self,image_size=224,patch_size=16,in_channels=3,embed_dim=192):
        super().__init__()
        if image_size % patch_size: raise ValueError("image_size must divide by patch_size")
        self.proj=nn.Conv2d(in_channels,embed_dim,patch_size,stride=patch_size)
    def forward(self,x):
        return self.proj(x).flatten(2).transpose(1,2)

def main():
    x=torch.randn(2,3,224,224)
    tokens=PatchEmbedding()(x)
    print("Tokens:",tuple(tokens.shape),"= batch, number_of_patches, embedding_dim")

if __name__=="__main__": main()
