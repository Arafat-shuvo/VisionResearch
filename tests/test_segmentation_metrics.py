import numpy as np
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

ROOT=Path(__file__).resolve().parents[1]
def load(path,name):
    spec=spec_from_file_location(name,ROOT/path); mod=module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_dice_and_iou_identical_masks():
    m=load("09-image-segmentation/metrics/demo.py","seg_metrics")
    a=np.eye(5,dtype=bool)
    assert np.isclose(m.dice_score(a,a),1.0)
    assert np.isclose(m.iou_score(a,a),1.0)

def test_empty_masks_defined_as_per_documentation():
    m=load("09-image-segmentation/metrics/demo.py","seg_metrics_empty")
    z=np.zeros((3,3),bool)
    assert m.dice_score(z,z)==1.0
    assert m.iou_score(z,z)==1.0
