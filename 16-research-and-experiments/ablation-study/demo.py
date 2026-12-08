"""Create a transparent ablation comparison table."""
experiments = [
    {"variant": "baseline", "attention": False, "augmentation": False, "dice": 0.871},
    {"variant": "+ attention", "attention": True, "augmentation": False, "dice": 0.883},
    {"variant": "+ augmentation", "attention": False, "augmentation": True, "dice": 0.879},
    {"variant": "full model", "attention": True, "augmentation": True, "dice": 0.891},
]
for row in experiments:
    print(f"{row['variant']:18} attention={row['attention']!s:5} "
          f"augmentation={row['augmentation']!s:5} Dice={row['dice']:.3f}")
print("Illustrative values only; replace with results from controlled experiments.")
