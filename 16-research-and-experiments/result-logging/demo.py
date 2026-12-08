"""Write experiment results to a CSV file."""
import csv
from pathlib import Path

rows = [
    {"seed": 1, "model": "baseline", "dice": 0.88},
    {"seed": 2, "model": "baseline", "dice": 0.89},
]
output = Path("experiment_results.csv")
with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Wrote:", output.resolve())
