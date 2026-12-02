"""Replay modular 3D runtime against preserved original encoded GPU arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT=Path(__file__).parent
EXPERIMENTS=ROOT.parents[1]/"code/tensor-inference-experiments"
sys.path.insert(0,str(EXPERIMENTS/"scripts"))
import convolution3d_runtime as runtime
from array_evidence_audit import digest
from ltx_capture_data import call,load
from winograd_streaming import use_product_backend


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit",type=int,default=3)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False)
    assert not subprocess.check_output(["git","status","--porcelain"],cwd=EXPERIMENTS)
    original=ROOT/"ltx-3d-hybrid-full-20261202"
    parent=json.loads((original/"report.json").read_text())
    capture=load(EXPERIMENTS/"results/ltx-bitchecked-native128-20261202",
                 parent=EXPERIMENTS/"results/ltx-rehydrated-owned128-20261202")
    library=EXPERIMENTS/"deps/tensor-inference-engine/build-packed-checked/libtensor_inference_engine_torch.so"
    assert digest(library)==parent["library_sha256"]=="8aead96d8971cf451966408a59cae6214aefac6564060fa5006d4988c1bb838a"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    report=dict(status="running",scope=__doc__,
                experiments=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=EXPERIMENTS,text=True).strip(),dirty=False),original_report_sha256=digest(original/"report.json"),
                script_sha256=digest(Path(__file__)),library_sha256=digest(library),
                sources={name:digest(EXPERIMENTS/"scripts"/name) for name in
                    ("convolution3d_runtime.py","block_scale_formats.py","encoded_block_products.py",
                     "winograd_streaming.py","winograd_reference.py","symbolic_fourier.py",
                     "symbolic_fourier_46.py","tensor_filter_forms.py","ltx_capture_data.py")},operators=[])
    shutil.copyfile(EXPERIMENTS/"scripts/convolution3d_runtime.py",args.output/"executed-convolution3d-runtime.py")
    matched=0

    def compare(actual,expected,label):
        nonlocal matched
        actual=actual.detach().cpu().numpy()
        if actual.shape!=expected.shape or actual.dtype!=expected.dtype or actual.tobytes()!=expected.tobytes():
            report.update(status="failed",failure=label)
            (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
            if actual.shape==expected.shape:
                where=np.flatnonzero(actual.ravel()!=expected.ravel())[:32]
                np.savez_compressed(args.output/"mismatch.npz",indices=where,
                                    actual=actual.ravel()[where],expected=expected.ravel()[where])
            raise AssertionError(label)
        matched+=1

    with use_product_backend("engine",library):
        for number in range(args.limit):
            _,data=call(capture,number)
            patches=torch.from_numpy(data["patches"]).cuda()
            weight=torch.from_numpy(data["weight"]).cuda()
            bias=torch.from_numpy(data["bias"]).cuda()
            op=parent["operators"][number]
            with np.load(original/op["arrays"]) as a:
                outputs={key:a[key].copy() for key in a.files if key.endswith("__output")}
            rows=[]
            for name in runtime.SCHEMES:
                plan=runtime.prepare(weight,name)
                state=runtime.encode_source(patches,plan)
                products,work=runtime.multiply(state,plan)
                old=next(row for row in op["schemes"] if row["scheme"]==name)
                with np.load(original/old["arrays"]) as arrays:
                    values={"codes":state.codes,"scales":state.scales,
                            "weight_codes":plan.weights.codes,"weight_scales":plan.weights.scales,
                            "lhs_nonzero":state.lhs_nonzero,"rhs_nonzero":plan.rhs_nonzero,
                            "plane_products":products}
                    if "output_transform" in arrays.files:
                        values["output_transform"]=plan.output_transform
                    for key,value in values.items():
                        compare(value,arrays[key],f"op{number}/{name}/{key}")
                for key in ("activation_groups","activation_scale_logical_bits","integer_partial_vectors",
                            "output_dequant_scalar_multiplications","weight_code_bytes","weight_scale_bytes",
                            "source_code_bytes","source_scale_bytes","logical_real_products","logical_source_rows","Kgroups","Npanels"):
                    assert work[key]==old[key],(number,name,key)
                assert work["conditional_zero_gated_vectors"]==old["zero_gated_vectors"]
                value=runtime.inverse(products,plan,len(patches))+bias[None,:,None,None,None]
                compare(value,outputs[name+"__output"],f"op{number}/{name}/output")
                if name=="temporal-f2-spatial-sfc46":
                    value=runtime.inverse(products,plan,len(patches),graph="temporal-factorized")+bias[None,:,None,None,None]
                    compare(value,outputs[name+"-factorized-inverse__output"],f"op{number}/{name}/factorized-output")
                rows.append(dict(scheme=name,matched=True))
                print(number,name,"PASS",matched,flush=True)
            report["operators"].append(dict(operator=number,schemes=rows))
            report["matched_arrays"]=matched
            (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    report["status"]="complete"
    (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("COMPLETE",len(report["operators"]),matched,flush=True)


if __name__=="__main__":
    main()
