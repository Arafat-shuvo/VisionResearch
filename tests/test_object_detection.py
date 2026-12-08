import numpy as np
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_module(relative_path, name):
    spec = spec_from_file_location(name, ROOT / relative_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_box_iou_identical_boxes_is_one():
    module = load_module("08-object-detection/anchors-iou/demo.py", "anchors_demo")
    assert np.isclose(module.box_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

def test_nms_suppresses_overlapping_lower_score_box():
    module = load_module("08-object-detection/evaluation-nms/demo.py", "nms_demo")
    boxes = np.array([[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]], float)
    scores = np.array([0.9, 0.8, 0.7])
    assert module.nms(boxes, scores, 0.5) == [0, 2]
