# VisionResearch

An open-source research and implementation laboratory for **Computer Vision**, **Deep Learning**, **Medical Image Analysis**, **Vision Transformers**, and reproducible AI experiments.

> Repository structure follows a 17-part learning and research roadmap, from Python and classical vision to modern foundation models and medical AI.

## Research scope

- Image processing, OpenCV, and classical computer vision
- Machine learning and deep neural networks for visual tasks
- CNN architectures, object detection, and image segmentation
- Vision Transformers and hybrid CNN-transformer models
- Medical imaging: MRI, CT, X-ray, retinal imaging, and 3D analysis
- Video understanding, tracking, 3D vision, and generative models
- Self-supervised learning, foundation models, and reproducible experiments

## Repository map

| Section | Focus |
|---|---|
| 01 | Python for Computer Vision |
| 02 | Image Processing |
| 03 | OpenCV |
| 04 | Classical Computer Vision |
| 05 | Machine Learning for CV |
| 06 | Deep Learning for CV |
| 07 | CNN Architectures |
| 08 | Object Detection |
| 09 | Image Segmentation |
| 10 | Vision Transformers |
| 11 | Medical Image Analysis |
| 12 | Video Computer Vision |
| 13 | 3D Computer Vision |
| 14 | Generative Vision |
| 15 | Self-Supervised and Foundation Models |
| 16 | Research and Experiments |
| 17 | Projects |

## Getting started

Recommended environment: Python 3.10–3.12. Some packages (especially deep-learning frameworks) may not yet support every newest Python release.

```bash
git clone https://github.com/Arafat-shuvo/VisionResearch.git
cd VisionResearch

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate

pip install -r requirements.txt
pip install -e .
```

For GPU-enabled PyTorch, install the build that matches your operating system and CUDA setup by following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Recommended structure inside each topic

As implementations are added, topic folders should contain as appropriate:

- `README.md` — concepts, mathematical intuition, references, and usage
- `implementation.py` — focused implementation
- `train.py`, `evaluate.py`, `inference.py` — reproducible experiment pipeline
- `config.yaml` — experiment configuration
- `notebooks/` — exploratory and educational notebooks
- `results/` — plots and metrics (not large raw datasets or model weights)

## Research standards

Experiments should document dataset versions, preprocessing, train/validation/test splits, random seeds, hardware, package versions, hyperparameters, and evaluation metrics. Avoid data leakage and use patient-independent splits for medical datasets whenever applicable.

Common metrics include accuracy, precision, recall, macro-F1, ROC-AUC, Dice, IoU, mAP, parameter count, FLOPs, and inference latency. Select metrics appropriate to the task and report limitations.

## Data and model weights

Datasets and large pretrained weights are intentionally not committed. Follow each dataset's license and access requirements. Store local data outside version control; use Git LFS or a model/data hosting service only when appropriate.

## Disclaimer

Medical-imaging code in this repository is for research and educational purposes only. It is not a clinically validated medical device and must not be used to make patient-care decisions.

## Contributing

Issues, reproducible bug reports, literature notes, benchmarks, and well-documented implementations are welcome. Include citations for methods reproduced from papers and clearly distinguish reproduced results from original experiments.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
