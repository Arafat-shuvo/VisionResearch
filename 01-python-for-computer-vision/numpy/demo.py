"""NumPy image-array fundamentals using a generated RGB image."""
import numpy as np

def main():
    y, x = np.mgrid[0:256, 0:256]
    image = np.stack((x, y, (x + y) // 2), axis=-1).astype(np.uint8)
    print('shape:', image.shape, 'dtype:', image.dtype)
    print('min/max:', int(image.min()), int(image.max()))
    normalized = image.astype(np.float32) / 255.0
    red_mask = image[..., 0] > 127
    print('normalized range:', float(normalized.min()), float(normalized.max()))
    print('pixels with red > 127:', int(red_mask.sum()))
    print('horizontal flip shape:', image[:, ::-1].shape)

if __name__ == '__main__':
    main()
