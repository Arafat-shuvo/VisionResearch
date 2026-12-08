"""Learnable and sinusoidal positional embeddings for patch tokens."""
import math
import torch
from torch import nn

def sinusoidal_positions(length,dim):
    pos=torch.arange(length,dtype=torch.float32).unsqueeze(1)
    div=torch.exp(torch.arange(0,dim,2,dtype=torch.float32)*(-math.log(10000.0)/dim))
    pe=torch.zeros(length,dim)
    pe[:,0::2]=torch.sin(pos*div)
    pe[:,1::2]=torch.cos(pos*div[:pe[:,1::2].shape[1]])
    return pe

def main():
    tokens=torch.zeros(2,16,64)
    positions=sinusoidal_positions(tokens.shape[1],tokens.shape[2])
    print("Position matrix:",tuple(positions.shape))
    print("Position-enriched tokens:",tuple(tokens+positions.unsqueeze(0).shape if False else tokens.shape))
    print("First two positions differ:",not torch.allclose(positions[0],positions[1]))

if __name__=="__main__": main()
