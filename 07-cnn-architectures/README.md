# 07 — CNN Architectures

A compact PyTorch model-zoo study of influential convolutional neural networks. These are educational reference implementations, not exact reproductions of every paper detail or pretrained checkpoints.

## Architectures
- **LeNet-5:** early convolutional network for small grayscale images.
- **AlexNet/VGG:** deeper stacks of convolutions and pooling.
- **ResNet:** residual/skip connections to improve optimization of deeper networks.
- **DenseNet:** dense feature reuse through concatenated feature maps.
- **MobileNet/EfficientNet:** efficient design using depthwise separable convolution and compound scaling concepts.

## Shape-check demos
```bash
python 07-cnn-architectures/lenet/demo.py
python 07-cnn-architectures/vgg/demo.py
python 07-cnn-architectures/resnet/demo.py
python 07-cnn-architectures/densenet/demo.py
python 07-cnn-architectures/mobilenet/demo.py
```

Requires PyTorch. Each script runs a random tensor through a small architecture and prints output shape; it does not train or claim accuracy.

## Architecture comparison
Compare parameter count, FLOPs/MACs, memory, throughput, latency, input resolution and accuracy under the same dataset, split, augmentation, optimizer and compute budget. Report whether pretrained weights were used. For medical imaging, avoid random image-level splits when patients have multiple scans.
