"""Compare portable native capture numerics to the preserved original capture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

root=Path(__file__).parent
central=root.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--resolution",type=int,choices=(128,256),required=True)
parser.add_argument("--bitchecked",action="store_true")
args=parser.parse_args()
old=root/("ltx-bear-native-3d-capture-20261202" if args.resolution==128 else "ltx-bear-native-3d-followup256-20261202")
prefix="ltx-bitchecked" if args.bitchecked else "ltx-portable"
new=central/f"code/tensor-inference-experiments/results/{prefix}-native{args.resolution}-20261202"
a=json.loads((old/"report.json").read_text());b=json.loads((new/"report.json").read_text())
assert a["status"]==b["status"]=="complete"
if args.bitchecked: assert b["capture_matches_native_bytes"]
assert a["native_dense_macs"]==b["native_dense_macs"]
assert len(a["calls"])==len(b["calls"])==45
checked=0
for filename in ["baseline.npz"]+[row["arrays"] for row in a["calls"]]:
    with np.load(old/filename) as aa,np.load(new/filename) as bb:
        for key in bb.files:
            first,second=aa[key],bb[key]
            assert first.dtype==second.dtype and first.shape==second.shape and first.tobytes()==second.tobytes(),(filename,key)
            checked+=1
for x,y in zip(a["calls"],b["calls"]):
    for key in ("layer","input_shape","output_shape","kernel","stride","dilation","groups","module_padding","padding_mode","macs","eligible","samples","complete_regions","unpaired_frames","spatial_tail","weight_sha256"):
        assert x[key]==y[key],(key,x["layer"])
result=dict(status="complete",scope=__doc__,resolution=args.resolution,calls=45,byteexact_arrays=checked,
            original_report_sha256=hashlib.sha256((old/"report.json").read_bytes()).hexdigest(),
            portable_report_sha256=hashlib.sha256((new/"report.json").read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(root/f"{prefix}-capture-regression-{args.resolution}-20261202.json").write_text(json.dumps(result,indent=2)+"\n")
print("COMPLETE",args.resolution,checked,"byte-exact arrays")
