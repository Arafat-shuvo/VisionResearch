import numpy as np

def describe(name, array):
    print(f'{name}: shape={array.shape}, dtype={array.dtype}, min={array.min()}, max={array.max()}')

def main():
    gray=np.arange(0,256,dtype=np.uint8).reshape(16,16)
    rgb=np.stack([gray, np.flipud(gray), np.full_like(gray,127)],axis=-1)
    describe('grayscale',gray); describe('RGB',rgb)
    print('One pixel (row 0, col 0):',rgb[0,0].tolist())
    print('HWC -> CHW shape:',np.transpose(rgb,(2,0,1)).shape)
if __name__=='__main__': main()
