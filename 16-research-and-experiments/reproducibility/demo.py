"""Set seeds and print a compact experiment configuration."""
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    print("PyTorch:", torch.__version__)
except ImportError:
    print("PyTorch not installed; seeded Python and NumPy only.")
config = {"seed": SEED, "image_size": 224, "batch_size": 16, "learning_rate": 1e-3}
print("Experiment config:", config)
