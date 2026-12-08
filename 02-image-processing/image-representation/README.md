# Image Representation

Digital images are sampled signals stored as arrays. Important properties include width, height, channel count, bit depth, color order and dynamic range. A grayscale image is H×W; a color image is commonly H×W×3. Medical images may use higher bit depths and physical spacing metadata, so avoid assuming every image is uint8 RGB.
