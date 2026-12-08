# VisionResearch
### A Practical Computer Vision, Deep Learning & Medical AI Research Repository

<p align="center">
  <strong>Learn • Implement • Experiment • Evaluate • Research</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Focus-Computer%20Vision-blue" alt="Computer Vision">
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-orange" alt="PyTorch">
  <img src="https://img.shields.io/badge/Medical%20AI-Research-green" alt="Medical AI">
  <img src="https://img.shields.io/badge/Sections-17-purple" alt="17 Sections">
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="MIT License">
</p>

**VisionResearch** is an educational and research-oriented repository for studying and implementing modern computer vision methods. It is organized as a 17-section roadmap, progressing from Python-based image processing and classical computer vision to deep learning, medical image analysis, foundation models, 3D vision, and complete research projects.

The goal is to maintain a structured collection of readable implementations, runnable demonstrations, experiment utilities, and project blueprints that can support both learning and research development.

---

## Table of Contents

- [Research Scope](#research-scope)
- [Repository Roadmap](#repository-roadmap)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Running the Examples](#running-the-examples)
- [Dependencies](#dependencies)
- [Research and Reproducibility](#research-and-reproducibility)
- [Medical Imaging Guidelines](#medical-imaging-guidelines)
- [Datasets and Pretrained Models](#datasets-and-pretrained-models)
- [Current Implementation Status](#current-implementation-status)
- [Contributing](#contributing)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## Research Scope

VisionResearch covers the following areas:

- **Image Processing:** image representation, color spaces, filtering, restoration, and morphology.
- **Classical Computer Vision:** feature detection, feature description, matching, and traditional segmentation.
- **Machine Learning for Vision:** feature engineering, dimensionality reduction, classification, and clustering.
- **Deep Learning:** neural networks, optimization, regularization, transfer learning, and training pipelines.
- **CNN Architectures:** LeNet, VGG, ResNet, DenseNet, and MobileNet concepts.
- **Object Detection:** bounding boxes, anchors, IoU, detector architectures, and non-maximum suppression.
- **Image Segmentation:** semantic segmentation, U-Net, augmentation, Dice, and IoU.
- **Vision Transformers:** patch embeddings, self-attention, positional encoding, and ViT.
- **Medical Image Analysis:** MRI/CT volume handling, normalization, preprocessing, and 3D metrics.
- **Video Computer Vision:** video I/O, frame sampling, optical flow, and tracking.
- **3D Computer Vision:** point clouds, voxelization, camera projection, and stereo depth.
- **Generative Vision:** autoencoders, VAEs, GANs, and diffusion concepts.
- **Self-Supervised Learning:** contrastive learning, masked image modeling, and visual embeddings.
- **Research Engineering:** reproducibility, confidence intervals, ablation studies, and experiment logging.

## Repository Roadmap

| No. | Section | Main Topics |
|:--:|---|---|
| 01 | [Python for Computer Vision](01-python-for-computer-vision/) | NumPy, Matplotlib, image arrays, visualization |
| 02 | [Image Processing](02-image-processing/) | Color spaces, filtering, edges, thresholding, morphology |
| 03 | [OpenCV](03-opencv/) | Image/video I/O, calibration, features, optical flow |
| 04 | [Classical Computer Vision](04-classical-computer-vision/) | Harris, SIFT, SURF, HOG, Haar cascades |
| 05 | [Machine Learning for CV](05-machine-learning-for-cv/) | Features, PCA, classification, clustering, evaluation |
| 06 | [Deep Learning for CV](06-deep-learning-for-cv/) | Backpropagation, MLP, training, regularization, transfer learning |
| 07 | [CNN Architectures](07-cnn-architectures/) | LeNet, VGG, ResNet, DenseNet, MobileNet |
| 08 | [Object Detection](08-object-detection/) | IoU, anchors, YOLO/SSD/Faster R-CNN concepts, NMS |
| 09 | [Image Segmentation](09-image-segmentation/) | Dice/IoU, thresholding, watershed, U-Net, augmentation |
| 10 | [Vision Transformers](10-vision-transformers/) | Patch embedding, attention, ViT, positional encoding |
| 11 | [Medical Image Analysis](11-medical-image-analysis/) | MRI volumes, normalization, preprocessing, medical metrics |
| 12 | [Video Computer Vision](12-video-computer-vision/) | Video I/O, frame sampling, optical flow, tracking |
| 13 | [3D Computer Vision](13-3d-computer-vision/) | Point clouds, voxels, projection, stereo depth |
| 14 | [Generative Vision](14-generative-vision/) | Autoencoders, VAE, GAN, diffusion |
| 15 | [Self-Supervised & Foundation Models](15-self-supervised-and-foundation-models/) | Contrastive learning, masking, embeddings, pretrained backbones |
| 16 | [Research & Experiments](16-research-and-experiments/) | Seeds, metric aggregation, bootstrap CI, ablations, logging |
| 17 | [End-to-End Projects](17-projects/) | Classification, segmentation, detection, medical AI, tracking |

## Repository Structure

```text
VisionResearch/
├── 01-python-for-computer-vision/
├── 02-image-processing/
├── 03-opencv/
├── 04-classical-computer-vision/
├── 05-machine-learning-for-cv/
├── 06-deep-learning-for-cv/
├── 07-cnn-architectures/
├── 08-object-detection/
├── 09-image-segmentation/
├── 10-vision-transformers/
├── 11-medical-image-analysis/
├── 12-video-computer-vision/
├── 13-3d-computer-vision/
├── 14-generative-vision/
├── 15-self-supervised-and-foundation-models/
├── 16-research-and-experiments/
├── 17-projects/
├── datasets/
├── notebooks/
├── pretrained-models/
├── utilities/
├── tests/
├── docs/
├── resources/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── LICENSE
```

Individual topic folders contain explanatory README files and focused Python demonstrations. The exact contents vary by topic.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Arafat-shuvo/VisionResearch.git
cd VisionResearch
```

### 2. Create a virtual environment

Python **3.10–3.12** is recommended for broad compatibility with scientific and deep-learning packages.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Some examples require optional packages or a compatible PyTorch/torchvision installation. Follow the instructions in the relevant section README.

### 4. Install PyTorch

For GPU acceleration, choose the PyTorch installation command that matches your operating system and CUDA environment:

- [Official PyTorch installation selector](https://pytorch.org/get-started/locally/)

Verify the installation:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

---

## Running the Examples

Run commands from the repository root. Most examples use synthetic data, so you can explore the concepts without downloading a dataset.

### Sections 01–04: Foundations and Classical CV

```bash
python 01-python-for-computer-vision/numpy/demo.py
python 01-python-for-computer-vision/matplotlib/demo.py
python 02-image-processing/filtering/demo.py
python 02-image-processing/edge-detection/demo.py
python 02-image-processing/thresholding/demo.py
python 03-opencv/feature-detection/demo.py
python 04-classical-computer-vision/harris-corner/demo.py
python 04-classical-computer-vision/hog/demo.py
```

### Sections 05–08: Machine Learning, Deep Learning and Detection

```bash
python 05-machine-learning-for-cv/classification/demo.py
python 05-machine-learning-for-cv/dimensionality-reduction/demo.py
python 06-deep-learning-for-cv/mlp-classification/demo.py
python 06-deep-learning-for-cv/training-pipeline/demo.py
python 07-cnn-architectures/resnet/demo.py
python 07-cnn-architectures/mobilenet/demo.py
python 08-object-detection/anchors-iou/demo.py
python 08-object-detection/evaluation-nms/demo.py
```

### Sections 09–12: Segmentation, Transformers, Medical Imaging and Video

```bash
python 09-image-segmentation/metrics/demo.py
python 09-image-segmentation/unet/demo.py
python 10-vision-transformers/patch-embedding/demo.py
python 10-vision-transformers/self-attention/demo.py
python 11-medical-image-analysis/intensity-normalization/demo.py
python 11-medical-image-analysis/medical-metrics/demo.py
python 12-video-computer-vision/frame-sampling/demo.py
python 12-video-computer-vision/tracking/demo.py
```

### Sections 13–17: 3D, Generative Models and Research

```bash
python 13-3d-computer-vision/point-clouds/demo.py
python 13-3d-computer-vision/camera-projection/demo.py
python 13-3d-computer-vision/stereo-depth/demo.py
python 14-generative-vision/autoencoder/demo.py
python 14-generative-vision/vae/demo.py
python 14-generative-vision/diffusion/demo.py
python 15-self-supervised-and-foundation-models/contrastive-learning/demo.py
python 15-self-supervised-and-foundation-models/embeddings/demo.py
python 15-self-supervised-and-foundation-models/pretrained-backbones/demo.py
python 16-research-and-experiments/reproducibility/demo.py
python 16-research-and-experiments/bootstrap-ci/demo.py
python 16-research-and-experiments/result-logging/demo.py
```

For the complete list of examples and topic-specific requirements, see each section's README.

## Dependencies

The repository uses common scientific Python and computer-vision libraries, including:

| Library | Typical Use |
|---|---|
| NumPy | Numerical operations and image arrays |
| Matplotlib | Visualization and plots |
| OpenCV | Image processing, video, and geometry |
| scikit-learn | Classical ML and evaluation |
| SciPy | Scientific computing and medical-image metrics |
| PyTorch | Deep learning and model implementations |
| torchvision | Vision datasets, transforms, and pretrained models |
| nibabel (optional) | NIfTI medical-image files |
| pytest | Unit testing |

Install optional packages only when needed. Deep-learning framework installation can depend on Python version, operating system, and CUDA compatibility.

## Research and Reproducibility

For experiments intended for reports or publications, document:

1. Dataset name, version, license, and access date.
2. Inclusion/exclusion criteria and preprocessing pipeline.
3. Train/validation/test split strategy and split identifiers.
4. Random seeds and number of independent runs.
5. Model architecture, parameter count, and initialization.
6. Optimizer, learning rate, scheduler, batch size, and training epochs.
7. Hardware, software versions, runtime, and compute budget.
8. Evaluation metrics, confidence intervals, and statistical methods.
9. Ablation settings and baseline comparisons.
10. Limitations, failure cases, and external validation status.

Do not treat a single run as conclusive evidence. Avoid tuning on the test set. For medical datasets, split at the patient level before creating slices, patches, or derived samples.

## Medical Imaging Guidelines

Medical-imaging workflows require particular care:

- Preserve image orientation, affine transforms, voxel spacing, and modality metadata.
- Apply patient-independent data splits to prevent leakage.
- Use interpolation appropriate to the data type; nearest-neighbor interpolation is generally appropriate for discrete segmentation labels.
- Report per-class and per-region performance where relevant.
- Consider Dice, IoU, Hausdorff distance (including HD95), sensitivity, and specificity according to the task.
- Include uncertainty, failure analysis, and external validation where possible.

Research code and retrospective benchmark results do not establish clinical validity.

## Datasets and Pretrained Models

Datasets and large model-weight files are not included by default. This keeps the repository lightweight and avoids redistributing content without permission.

Before using a dataset or pretrained model:

- Read its license and terms of use.
- Follow its citation requirements.
- Keep private or restricted data out of Git history.
- Store large files outside the repository or use an appropriate data/model hosting solution.
- Record the exact dataset and checkpoint version used in each experiment.

## Current Implementation Status

This repository currently provides topic notes, educational demos, research utilities, and project blueprints across 17 sections.

**Important distinction:** a runnable demonstration is not necessarily a trained model or a reproduced research result. Some examples are intentionally synthetic or shape-check only. No benchmark performance should be inferred unless a specific experiment includes its dataset, protocol, trained checkpoint, and evaluation results.

The codebase is being developed iteratively. Please report reproducible bugs with the command, environment, and full error message.

## Contributing

Contributions are welcome, including:

- Clear implementations and corrections.
- Mathematical explanations and diagrams.
- Reproducible notebooks and experiments.
- Unit tests and edge-case handling.
- Paper summaries and properly attributed reproductions.
- Improvements to documentation and project workflows.

When contributing, keep examples focused, document dependencies, cite the original method or paper, and avoid unsupported performance claims.

## Disclaimer

VisionResearch is intended for **educational and research purposes only**. It is not a clinically validated medical device. Do not use this repository as the sole basis for diagnosis, treatment, or other patient-care decisions.

## License

This project is distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
