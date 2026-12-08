import importlib.util
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"01-python-for-computer-vision/numpy/array_operations.py"
spec=importlib.util.spec_from_file_location("array_operations",SOURCE)
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

def test_normalize_maps_values_to_unit_interval():
    result=module.normalize_image(np.array([[0,10],[20,30]],dtype=np.uint8))
    assert result.dtype==np.float32
    assert result.min()==0.0 and result.max()==1.0

def test_normalize_constant_image_returns_zeros():
    result=module.normalize_image(np.full((4,4),7,dtype=np.uint8))
    assert np.all(result==0)
