"""Uniform temporal frame sampling from a sequence."""
import numpy as np

def uniform_indices(num_frames,num_samples):
    if num_frames<1 or num_samples<1: raise ValueError("Counts must be positive")
    return np.linspace(0,num_frames-1,num=min(num_frames,num_samples),dtype=int)

def main():
    ids=uniform_indices(240,16)
    print("Sampled frame indices:",ids.tolist())
    print("Sample count:",len(ids),"first/last:",int(ids[0]),int(ids[-1]))

if __name__=="__main__": main()
