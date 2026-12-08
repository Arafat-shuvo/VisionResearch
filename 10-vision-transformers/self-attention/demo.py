"""Scaled dot-product self-attention from first principles."""
import math
import torch

def scaled_dot_product_attention(q,k,v):
    scores=q @ k.transpose(-2,-1) / math.sqrt(q.shape[-1])
    weights=scores.softmax(dim=-1)
    return weights @ v,weights

def main():
    torch.manual_seed(0)
    q=torch.randn(2,4,8,16); k=torch.randn(2,4,8,16); v=torch.randn(2,4,8,16)
    out,weights=scaled_dot_product_attention(q,k,v)
    print("Output:",tuple(out.shape),"attention weights:",tuple(weights.shape))
    print("Each query's attention sums to:",weights.sum(-1)[0,0,0].item())

if __name__=="__main__": main()
