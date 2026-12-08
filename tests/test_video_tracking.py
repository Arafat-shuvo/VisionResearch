import numpy as np
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

ROOT=Path(__file__).resolve().parents[1]
def test_toy_tracker_associates_overlapping_boxes():
    path=ROOT/"12-video-computer-vision/tracking/demo.py"
    spec=spec_from_file_location("tracking_demo",path); mod=module_from_spec(spec); spec.loader.exec_module(mod)
    prev=np.array([[0,0,10,10]],float); curr=np.array([[1,1,11,11]],float)
    assert mod.associate(prev,curr,threshold=.5)[0][:2]==(0,0)
