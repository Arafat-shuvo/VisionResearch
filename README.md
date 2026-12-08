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

## Sections 01–04: runnable foundations

The first four sections include concept notes and runnable examples. Synthetic demonstrations require no external data; scripts marked with an image/video argument require your own input file.

```bash
# Install the core dependencies
pip install -r requirements.txt

# Section 01 — Python, NumPy and visualization
python 01-python-for-computer-vision/numpy/demo.py
python 01-python-for-computer-vision/matplotlib/demo.py
python 01-python-for-computer-vision/image-visualization/demo.py

# Section 02 — image processing
python 02-image-processing/color-spaces/demo.py
python 02-image-processing/filtering/demo.py
python 02-image-processing/edge-detection/demo.py
python 02-image-processing/thresholding/demo.py
python 02-image-processing/morphological-operations/demo.py
python 02-image-processing/image-transformation/demo.py
python 02-image-processing/image-restoration/demo.py

# Section 03 — OpenCV (provide your own files where required)
python 03-opencv/feature-detection/demo.py
python 03-opencv/feature-matching/demo.py image_a.jpg image_b.jpg
python 03-opencv/camera-calibration/calibrate.py path/to/checkerboard_images/
python 03-opencv/optical-flow/demo.py path/to/video.mp4

# Section 04 — classical computer vision
python 04-classical-computer-vision/harris-corner/demo.py
python 04-classical-computer-vision/surf/demo.py
python 04-classical-computer-vision/image-segmentation/demo.py

# Tests
pytest
```

## Research standards

Record dataset version, preprocessing, split strategy, random seeds, hardware, package versions, hyperparameters and metrics. Avoid data leakage; use patient-independent splits for medical datasets. Do not present synthetic demo outputs as benchmark results.

## Data and model weights

Datasets and large pretrained weights are not committed. Follow dataset licenses and access rules. Store local data outside version control.

## Disclaimer

Medical-imaging code is for research and education only. It is not a clinically validated medical device and must not guide patient-care decisions.

## License

MIT License. See [LICENSE](LICENSE).

## Sections 05–08: machine learning, deep learning and detection

The next four sections add runnable examples. The Section 05 examples use scikit-learn toy datasets; Sections 06–07 require PyTorch (and torchvision for transfer learning); Section 08 uses NumPy for detector geometry and post-processing concepts.

```bash
# Section 05 — machine learning for CV
python 05-machine-learning-for-cv/feature-extraction/demo.py
python 05-machine-learning-for-cv/dimensionality-reduction/demo.py
python 05-machine-learning-for-cv/classification/demo.py
python 05-machine-learning-for-cv/clustering/demo.py
python 05-machine-learning-for-cv/model-evaluation/demo.py

# Section 06 — deep learning (install PyTorch first)
python 06-deep-learning-for-cv/backpropagation/demo.py
python 06-deep-learning-for-cv/mlp-classification/demo.py
python 06-deep-learning-for-cv/training-pipeline/demo.py
python 06-deep-learning-for-cv/regularization/demo.py
python 06-deep-learning-for-cv/transfer-learning/demo.py

# Section 07 — CNN architecture shape checks (PyTorch)
python 07-cnn-architectures/lenet/demo.py
python 07-cnn-architectures/vgg/demo.py
python 07-cnn-architectures/resnet/demo.py
python 07-cnn-architectures/densenet/demo.py
python 07-cnn-architectures/mobilenet/demo.py

# Section 08 — object detection geometry and post-processing
python 08-object-detection/anchors-iou/demo.py
python 08-object-detection/yolo/demo.py
python 08-object-detection/ssd/demo.py
python 08-object-detection/faster-rcnn/demo.py
python 08-object-detection/evaluation-nms/demo.py

# Run repository tests
pytest
```

The CNN scripts are shape-check demonstrations, not trained models. Object-detection scripts illustrate box geometry and detector concepts; they do not claim detector accuracy or replace a complete training/evaluation pipeline.

## Sections 09–12: segmentation, transformers, medical imaging and video

```bash
# Section 09 — image segmentation
python 09-image-segmentation/metrics/demo.py
python 09-image-segmentation/thresholding/demo.py
python 09-image-segmentation/watershed/demo.py
python 09-image-segmentation/unet/demo.py
python 09-image-segmentation/augmentation/demo.py

# Section 10 — Vision Transformers (PyTorch)
python 10-vision-transformers/patch-embedding/demo.py
python 10-vision-transformers/self-attention/demo.py
python 10-vision-transformers/vit-classifier/demo.py
python 10-vision-transformers/positional-encoding/demo.py

# Section 11 — medical image analysis
python 11-medical-image-analysis/intensity-normalization/demo.py
python 11-medical-image-analysis/volume-handling/demo.py
python 11-medical-image-analysis/medical-metrics/demo.py
python 11-medical-image-analysis/preprocessing/demo.py

# Section 12 — video computer vision
python 12-video-computer-vision/video-io/demo.py
python 12-video-computer-vision/frame-sampling/demo.py
python 12-video-computer-vision/optical-flow/demo.py
python 12-video-computer-vision/tracking/demo.py

# Repository tests
pytest
```

The U-Net and ViT examples require PyTorch. The NIfTI reader optionally requires nibabel (`pip install nibabel`). Medical and segmentation examples are educational, not clinically validated.


## Sections 13–17: 3D vision, generative models and research projects

```bash
# Section 13 — 3D computer vision (NumPy)
python 13-3d-computer-vision/point-clouds/demo.py
python 13-3d-computer-vision/voxelization/demo.py
python 13-3d-computer-vision/camera-projection/demo.py
python 13-3d-computer-vision/stereo-depth/demo.py
python 13-3d-computer-vision/point-cloud-metrics/demo.py

# Section 14 — generative vision (PyTorch)
python 14-generative-vision/autoencoder/demo.py
python 14-generative-vision/vae/demo.py
python 14-generative-vision/gan/demo.py
python 14-generative-vision/diffusion/demo.py

# Section 15 — self-supervised and foundation models (PyTorch)
python 15-self-supervised-and-foundation-models/contrastive-learning/demo.py
python 15-self-supervised-and-foundation-models/masked-image-modeling/demo.py
python 15-self-supervised-and-foundation-models/embeddings/demo.py
python 15-self-supervised-and-foundation-models/pretrained-backbones/demo.py

# Section 16 — research and experiments
python 16-research-and-experiments/reproducibility/demo.py
python 16-research-and-experiments/metric-aggregation/demo.py
python 16-research-and-experiments/bootstrap-ci/demo.py
python 16-research-and-experiments/ablation-study/demo.py
python 16-research-and-experiments/result-logging/demo.py

# Section 17 — end-to-end project blueprints
# See 17-projects/README.md and individual project READMEs.

# Run all repository tests
pytest
```

Sections 13–16 demos are educational examples; they do not claim benchmark performance. Section 17 contains project blueprints and evaluation checklists rather than pretrained, production-ready systems. PyTorch examples require a compatible PyTorch installation. The pretrained ResNet demo may download weights on first run.
