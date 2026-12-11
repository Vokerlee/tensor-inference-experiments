"""Independent Laplace optimization and normalized paired-payback replay.

No producer or paired-payback policy helpers are imported. The lower-tail
threshold is optimized in the Laplace parameter rather than a KL root.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from audit_norm_probe_ceiling import independent_constant


ROOT=Path(__file__).resolve().parents[1]


def lower_threshold(count,risk):
    if math.log(risk)<=count*math.log(2/3):
        return 0.
    def threshold(theta):
        return (math.log(risk)-count*math.log1p(math.expm1(-3*theta)/3))/theta
    left,right=1e-12,1.
    while threshold(2*right)>threshold(right):
        right*=2
        assert right<2**20
    right*=2
    for _ in range(120):
        a=left+(right-left)/3;b=right-(right-left)/3
        if threshold(a)>threshold(b):right=b
        else:left=a
    return max(0.,threshold((left+right)/2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    raw=(args.directory/"report.json").read_bytes();report=json.loads(raw)
    assert report["status"]=="complete" and len(report["cases"])==8
    assert report["counts"]==list(range(1,128)) and report["total_risks"]==[.002,.02,.1]
    assert report["error_risk_fractions"]==[.1,.25,.5,.75,.9] and report["relative_budgets"]==[.005,.01,.02,.05]
    assert report["preparation_uses"]==[None,1,16,64] and report["paired_prices"]==[1.,1.25,1.5]
    assert report["moment_kappa"]==3 and report["arithmetic_allowances"]==0
    assert report["source_rounding_law_required"] is False
    assert report["reused_bank_causal_validity_established"] is False
    for name,identity in report["source_sha256"].items():
        assert sha256((ROOT/"scripts"/name).read_bytes()).hexdigest()==identity
    directory=ROOT/"reports/statistics/2026-12-11-norm-probe-sampling"
    manifest=json.loads((directory/"manifest.json").read_text());data=(directory/"evidence.zip").read_bytes()
    assert sha256(data).hexdigest()==manifest["capsule_sha256"]==report["input_capsule_sha256"]
    source_archive=zipfile.ZipFile(io.BytesIO(data));assert set(source_archive.namelist())==set(manifest["members"])
    for member,identity in manifest["members"].items():assert sha256(source_archive.read(member)).hexdigest()==identity
    source=json.loads(source_archive.read("report.json"));assert manifest["report_sha256"]==report["input_report_sha256"]
    table=np.empty((3,5,127,2))
    for r,total in enumerate([.002,.02,.1]):
        for split,fraction in enumerate([.1,.25,.5,.75,.9]):
            for c,count in enumerate(range(1,128)):
                table[r,split,c]=[lower_threshold(count,total*fraction),
                    independent_constant(count,total*(1-fraction),"optimized_mgf")]
    np.testing.assert_allclose(table,report["calibration_constants"],rtol=1e-10,atol=1e-12)
    families={};replayed=0
    for record,parent in zip(report["cases"],source["cases"],strict=True):
        assert record["index"]==parent["index"] and record["matrix_shape"]==parent["matrix_shape"]
        assert record["input_statistics_sha256"]==parent["statistics_sha256"]
        payload=(args.directory/record["statistics"]).read_bytes();assert sha256(payload).hexdigest()==record["statistics_sha256"]
        with np.load(io.BytesIO(payload),allow_pickle=False) as actual, np.load(io.BytesIO(source_archive.read(parent["statistics"])),allow_pickle=False) as old:
            errors=old["error_squared"];reference=float(old["reference_squared"])
            np.testing.assert_array_equal(errors,actual["error_squared"]);assert reference==float(actual["reference_squared"])
            bounds=np.zeros((4,3,5,4,127,2));cost=np.full((4,3,5,4,4,3,127,2),np.inf);valid=np.zeros((3,5,127),dtype=bool)
            rows,k,n=record["matrix_shape"];panels=math.ceil(n/128);high=rows*panels*math.ceil(k/128)
            planes=next(d for d in range(1,8) if 127*sum(256**i for i in range(d))>=127*n)
            for r in range(3):
                for split in range(5):
                    for c,count in enumerate(range(1,128)):
                        minus,plus=table[r,split,c];slots=planes*count
                        valid[r,split,c]=minus>0 and slots<128
                        if not valid[r,split,c]:continue
                        for mode,error in enumerate(errors):
                            eta=float(error)/reference
                            for b,eps in enumerate([.005,.01,.02,.05]):
                                a=eps*eps*minus/plus;d=eta-a
                                bound=2*(eta+a)**2
                                separation=count*d*d
                                low=separation/(bound+separation) if d<0 else 0.
                                upper=bound/(bound+separation) if d>0 else 1.
                                bounds[mode,r,split,b,c]=[low,upper]
                        for prep,uses in enumerate([None,1,16,64]):
                            preparation=0 if uses is None else count*panels*math.ceil(k/128)/(high*uses)
                            accepted=(2*rows*math.ceil(k/128)+rows*panels*math.ceil(k/256))/high+preparation
                            for p,price in enumerate([1.,1.25,1.5]):
                                rejected=price+2*rows*math.ceil(k/128)/high+preparation
                                probability=bounds[:,r,split,:,c,::-1]
                                cost[:,r,split,:,prep,p,c]=probability*accepted+(1-probability)*rejected
            np.testing.assert_array_equal(valid,actual["valid_plans"])
            np.testing.assert_allclose(bounds,actual["admission_bounds"],rtol=1e-9,atol=1e-12)
            replayed+=bounds.size//2
            np.testing.assert_allclose(cost.min(axis=-2),actual["optimal_cost_intervals"],rtol=1e-10,atol=1e-12)
            selected=np.take_along_axis(cost,(actual["minimizing_counts"]-1)[...,None,:],axis=-2).squeeze(axis=-2)
            np.testing.assert_allclose(selected,cost.min(axis=-2),rtol=1e-10,atol=1e-12)
            for mode,e in enumerate(record["primary_examples"]):
                assert math.isclose(e["relative_error"],math.sqrt(float(errors[mode])/reference),rel_tol=1e-12)
                np.testing.assert_allclose(e["equal_split_costs"],cost[mode,0,2,3].min(axis=-2),rtol=1e-10,atol=1e-12)
                np.testing.assert_allclose(e["best_split_costs"],cost[mode,0,:,3].min(axis=0).min(axis=-2),rtol=1e-10,atol=1e-12)
                np.testing.assert_allclose(e["equal_split_count42_admission"],bounds[mode,0,2,3,41],rtol=1e-10,atol=1e-12)
            for count_text,profile in record["native_profiles"].items():
                count=int(count_text);slots=count*planes
                expected=dict(slots=slots,high_issues=high,fresh_preparation_issues=count*panels*math.ceil(k/128),
                    charged_preparation_ratio=0.,probe_weight_bf16_bytes=2*slots*k,prepared_raw_fp32_bytes=4*count*k,
                    high_phase_argument_bytes=5*rows*k+2*slots*k,low_phase_argument_bytes=3*rows*k+128*k,
                    high_probe_result_fp32_bytes=2*rows*128*4,native_argument_capacity_bytes=2*1024**2,
                    native_result_capacity_bytes=2*1024**2,storage_is_priced_as_energy=False,weight_load_and_conversion_cost_paid=False)
                assert profile==expected
                assert profile["high_phase_argument_bytes"]<=profile["native_argument_capacity_bytes"]
                assert profile["high_probe_result_fp32_bytes"]<=profile["native_result_capacity_bytes"]
        f=families.setdefault(record["network"],dict(high=0,always=np.zeros_like(cost),selective=np.zeros_like(cost),
            percase=np.zeros_like(cost.min(axis=-2))))
        f["high"]+=high;f["always"]+=high*cost;f["selective"]+=high*np.minimum(cost,1)
        f["percase"]+=high*np.minimum(cost,1).min(axis=-2)
    for name,f in families.items():
        record=report["families"][name];assert record["high_issues"]==f["high"]
        data=(args.directory/record["statistics"]).read_bytes();assert sha256(data).hexdigest()==record["statistics_sha256"]
        with np.load(io.BytesIO(data),allow_pickle=False) as actual:
            for policy in ["always","selective"]:
                value=f[policy]/f["high"]
                np.testing.assert_allclose(value.min(axis=-2),actual[policy+"_optimal_intervals"],rtol=1e-10,atol=1e-12)
                selected=np.take_along_axis(value,(actual[policy+"_minimizing_counts"]-1)[...,None,:],axis=-2).squeeze(axis=-2)
                np.testing.assert_allclose(selected,value.min(axis=-2),rtol=1e-10,atol=1e-12)
                np.testing.assert_allclose(record["equal_split_"+policy],actual[policy+"_optimal_intervals"][:,0,2,3],rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(f["percase"]/f["high"],actual["selective_percase_count_intervals"],rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(record["best_split_selective"],actual["selective_optimal_intervals"][:,0,:,3].min(axis=1),rtol=1e-10,atol=1e-12)
    assert replayed==243840
    result=dict(status="passed",cases=8,candidates=32,admission_bound_pairs_replayed=replayed,
        calibration_constants_replayed=3810,report_sha256=sha256(raw).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Analytic paid opportunity bounds; no sampled paired law, reuse proof, native arithmetic or energy result")
    (args.directory/"audit.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
