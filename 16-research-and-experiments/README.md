# 16. Research and Experiments

Build reproducible, auditable computer-vision experiments.

## Topics
- Configuration and random seeds
- Repeated-run metric aggregation
- Bootstrap confidence intervals
- Ablation-study planning
- CSV result logging

## Demos
```bash
python 16-research-and-experiments/reproducibility/demo.py
python 16-research-and-experiments/metric-aggregation/demo.py
python 16-research-and-experiments/bootstrap-ci/demo.py
python 16-research-and-experiments/ablation-study/demo.py
python 16-research-and-experiments/result-logging/demo.py
```

Use patient-level or subject-level splits where appropriate. Report the number of runs, seeds, confidence intervals, compute budget, and limitations. A confidence interval over repeated seeds does not replace external validation.
