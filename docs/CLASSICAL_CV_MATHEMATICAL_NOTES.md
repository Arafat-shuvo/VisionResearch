# Mathematical foundations for Sections 01–04

These notes provide the equations behind the runnable baselines. Symbols are defined locally to keep the notes self-contained.

## 1. Digital image representation

A grayscale image is a discrete function $I: \{0,\ldots,H-1\}\times\{0,\ldots,W-1\}\to\mathbb{R}$. A color image commonly stores three channels, e.g. RGB or BGR. An 8-bit unsigned image stores integer values in $[0,255]$; floating-point images commonly use $[0,1]$.

Min–max normalization:
\[
I_{norm}(x,y)=\frac{I(x,y)-I_{min}}{I_{max}-I_{min}+\epsilon}.
\]
For a constant image, return zeros rather than divide by zero.

## 2. Convolution and smoothing

A spatial filter computes
\[
(I*K)(x,y)=\sum_{u}\sum_{v} I(x-u,y-v)K(u,v).
\]
A normalized box kernel averages neighboring pixels. A Gaussian kernel is
\[
G_\sigma(x,y)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right).
\]
Median filtering is nonlinear and is often effective against impulse (salt-and-pepper) noise. Bilateral filtering combines spatial proximity and intensity similarity:
\[
I'(p)=\frac{1}{W_p}\sum_{q\in\Omega} I(q)
\exp\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right)
\exp\left(-\frac{\|I(p)-I(q)\|^2}{2\sigma_r^2}\right).
\]

## 3. Gradients and edges

The image gradient is $\nabla I=[I_x,I_y]^T$. Gradient magnitude and orientation are
\[
M=\sqrt{I_x^2+I_y^2},\qquad \theta=\operatorname{atan2}(I_y,I_x).
\]
Sobel approximates first derivatives using small convolution kernels. Canny combines smoothing, gradient estimation, non-maximum suppression, and hysteresis thresholding.

## 4. Thresholding and morphology

Global binary thresholding with threshold $T$ is
\[
B(x,y)=\begin{cases}1 & I(x,y)>T\\0 & \text{otherwise.}\end{cases}
\]
Otsu selects a threshold that maximizes between-class variance (equivalently minimizes within-class variance) over the image histogram. Adaptive thresholding estimates $T$ locally.

For a binary set $A$ and structuring element $B$, erosion shrinks foreground regions and dilation expands them. Opening is erosion followed by dilation; closing is dilation followed by erosion.

## 5. Geometric transformations

An affine transformation maps homogeneous coordinates by
\[
\begin{bmatrix}x'\\y'\\1\end{bmatrix}=
\begin{bmatrix}a&b&t_x\\c&d&t_y\\0&0&1\end{bmatrix}
\begin{bmatrix}x\\y\\1\end{bmatrix}.
\]
It preserves straight lines and parallelism, but not necessarily lengths or angles. Interpolation is required when sampling non-integer output coordinates.

## 6. Harris corner response

For local image gradients, form the second-moment matrix
\[
M=\sum_{(x,y)\in\Omega}w(x,y)
\begin{bmatrix}I_x^2&I_xI_y\\I_xI_y&I_y^2\end{bmatrix}.
\]
The Harris response is
\[
R=\det(M)-k\,\operatorname{trace}(M)^2.
\]
Large positive responses indicate corner-like neighborhoods; edge-like regions have one dominant eigenvalue.

## 7. HOG descriptor

HOG accumulates gradient-orientation votes into spatial cells, then normalizes neighboring cells in blocks. It represents local shape while reducing sensitivity to monotonic illumination changes. The descriptor depends on cell size, block size, block stride, and orientation-bin count; report these settings in experiments.

## 8. Feature matching

ORB uses binary descriptors and Hamming distance. SIFT uses floating-point descriptors commonly compared with Euclidean distance. A ratio test retains a nearest match $m_1$ when
\[
d(m_1)<\tau d(m_2),
\]
where $m_2$ is the second-nearest match and $\tau$ is a chosen threshold (often around 0.7–0.8). This is a heuristic; validate matches geometrically (e.g. with RANSAC homography) for stronger evidence.

## 9. Camera calibration

The pinhole camera model is
\[
s\begin{bmatrix}u\\v\\1\end{bmatrix}
=K[R\mid t]\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix},
\quad
K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}.
\]
Lens distortion parameters model deviations from ideal projection. Calibration estimates intrinsics and distortion by minimizing reprojection error across multiple views of a known calibration target.

## 10. Optical flow

Brightness constancy assumes $I(x,y,t)\approx I(x+u,y+v,t+1)$. Linearization yields
\[
I_xu+I_yv+I_t=0.
\]
This is one equation for two unknown flow components (the aperture problem). Lucas–Kanade assumes approximately constant flow in a local window and solves a weighted least-squares system over neighboring pixels.

## Experimental reporting

For each method, record input resolution, color space, preprocessing, parameters, runtime, and hardware. If ground truth is available, choose task-appropriate metrics (e.g. precision/recall for edges, IoU/Dice for segmentation, reprojection error for calibration). Never compare methods using different input data or undisclosed parameter tuning.
