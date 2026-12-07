from pathlib import Path
import subprocess
import sys


def test_original_selector_and_integer_correction_work_without_loading_torch():
    root = Path(__file__).resolve().parents[1]
    program = """
import sys
sys.path.insert(0,"scripts")
import numpy as np
from range_carry_precision import select,multiply
from post_affine_control import encode as coarse_encode
from winograd_precision_control import encode,Encoding
from one_sided_post_precision import Encoding as SameEncoding
assert Encoding is SameEncoding
rng=np.random.default_rng(42)
values=rng.normal(size=(2,3,256)).astype(np.float32)
values[:,0,:]=1
values[:,1,0]=60
values[:,2,:]=0
selected=select(values,coarse_encode(values,mode="zero-point8"),encode(values,9),threshold=4,gain=1.0)
assert selected.refined[:,1].all() and not selected.refined[:,2].any()
weights=rng.integers(-127,128,size=(2,256,128),dtype=np.int8)
partial,integer,work=multiply(selected,weights,threshold=4)
reference=(selected.codes.astype(np.float64)+selected.centers[...,None])@weights.astype(np.float64)
np.testing.assert_array_equal(integer,reference)
np.testing.assert_array_equal(partial,integer.astype(np.float32)*selected.steps[...,None])
assert work["matrix_high_vectors"]==0
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", program], cwd=root, check=True)
