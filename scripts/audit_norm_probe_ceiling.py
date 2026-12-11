"""Independent calibration optimization and saved-data acquisition-bound replay."""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def independent_constant(probes, delta, kind):
    tail = math.log(1 / delta)
    if kind == "hkz_closed":
        return probes + math.sqrt(4 * probes * tail) + 2 * tail
    # Minimize the Laplace upper threshold in theta, independently of the
    # producer's bisection of a chi-square rate in the threshold variable.
    def threshold(theta):
        return (tail - probes * math.log1p(-2 * theta) / 2) / theta
    left, right = 1e-12, 0.5 - 1e-12
    for _ in range(120):
        a = left + (right-left)/3
        b = right - (right-left)/3
        if threshold(a) < threshold(b):
            right = b
        else:
            left = a
    return threshold((left+right)/2)


def replay_upper(radii, norm_squared, budgets, alphas, probes, delta, c):
    r = np.sqrt(radii)[:,None,:]
    y = math.sqrt(norm_squared)
    eps = np.asarray(budgets)[None,:,None]
    alpha = np.asarray(alphas)[:,None,None]
    threshold2 = c * (1 + eps)**2 * r**2 / eps**2
    scaled = np.divide(threshold2,(y+r)**2,out=np.zeros_like(threshold2),where=(y+r)>0)
    moment = np.minimum(1,np.divide(probes,scaled,out=np.ones_like(scaled),where=scaled>0))
    active = scaled > probes
    tail = np.ones_like(scaled)
    exponent = np.maximum(0,(scaled[active] - probes - probes*np.log(scaled[active]/probes))/2)
    tail[active] = np.exp(-np.minimum(exponent,700))
    complete = alpha + (1-alpha)*np.minimum(moment,tail)
    complete = np.where(radii[:,None,:] > eps**2*norm_squared,
                        np.minimum(complete,alpha+delta),complete)
    return np.where(r==0,1,np.minimum(1,complete))


def digit_count(columns):
    for count in range(1,8):
        if sum(127 * 256**i for i in range(count)) >= 127*columns:
            return count
    raise ValueError("Unsupported complete output width")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    report_path=args.directory/"report.json"
    report=json.loads(report_path.read_text())
    assert report["status"]=="complete" and len(report["cases"])==8
    assert report["probe_counts"]==list(range(1,128))
    assert report["probe_risks"]==[0.05,0.01,0.001] and report["bits"]==[4,6,8]
    assert report["calibrations"]==["hkz_closed","optimized_mgf"]
    assert report["layouts"]==["optimistic_one_plane","bounded_signed_byte_planes"]
    original=ROOT/"reports/statistics/2026-12-11-full-output-opportunity"
    manifest=json.loads((original/"manifest.json").read_text())
    raw=(original/"evidence.zip").read_bytes()
    assert sha256(raw).hexdigest()==report["input_capsule_sha256"]==manifest["capsule_sha256"]
    source=zipfile.ZipFile(io.BytesIO(raw))
    source_report_bytes=source.read("report.json")
    assert sha256(source_report_bytes).hexdigest()==report["input_report_sha256"]
    previous=json.loads(source_report_bytes)
    assert report["configurations"]==previous["configurations"]
    assert report["relative_budgets"]==previous["relative_budgets"]
    constants=np.array([[[independent_constant(s,d,c) for s in range(1,128)]
                         for d in report["probe_risks"]] for c in report["calibrations"]])
    np.testing.assert_allclose(constants,report["calibration_constants"],rtol=1e-11,atol=0)
    aggregates={}
    checked=0
    for record,old in zip(report["cases"],previous["cases"],strict=True):
        assert record["index"]==old["index"]
        data=source.read(old["statistics"])
        assert sha256(data).hexdigest()==record["source_statistics_sha256"]==old["statistics_sha256"]
        with np.load(io.BytesIO(data),allow_pickle=False) as arrays:
            radii=arrays["cohort_radii_squared"].copy()
            denominator=float(arrays["reference_squared"].sum())
        path=args.directory/record["statistics"]
        assert sha256(path.read_bytes()).hexdigest()==record["statistics_sha256"]
        with np.load(path,allow_pickle=False) as arrays:
            saved={k:arrays[k].copy() for k in arrays.files}
        upper=np.empty((2,3,127,72,4,3))
        for c in range(2):
            for d,delta in enumerate(report["probe_risks"]):
                for s in range(127):
                    upper[c,d,s]=replay_upper(radii,denominator,report["relative_budgets"],
                        [v["alpha"] for v in report["configurations"]],s+1,delta,float(constants[c,d,s]))
        np.testing.assert_allclose(saved["upper_acceptance"],upper,rtol=1e-10,atol=1e-14)
        assert np.isfinite(upper).all() and np.all((upper>=0)&(upper<=1))
        checked+=upper.size
        m,k,n=record["matrix_shape"]
        high=m*math.ceil(k/128)*math.ceil(n/128)
        assert high==record["high_issues"]
        values=np.full((2,3,*upper.shape),np.inf)
        validity=np.zeros((2,127),dtype=bool)
        for layout in range(2):
            for s in range(1,128):
                slots=s*(1 if layout==0 else digit_count(n))
                if slots>=128: continue
                validity[layout,s-1]=True
                accept=m*math.ceil(k/256)*math.ceil((n+slots)/128)/high
                for p,price in enumerate(report["pair_prices"]):
                    reject=price+m*math.ceil(k/256)/high
                    values[layout,p,:,:,s-1]=accept+(1-upper[:,:,s-1])*(reject-accept)
        np.testing.assert_array_equal(saved["valid_plans"],validity)
        selected=np.minimum(1,values)
        percase=selected.min(axis=4)
        width=percase.min(axis=-1)
        np.testing.assert_allclose(saved["selected_count_cost"],percase,rtol=1e-11,atol=1e-14)
        np.testing.assert_allclose(saved["selected_count_width_cost"],width,rtol=1e-11,atol=1e-14)
        sample=record["primary_example"]
        ci=next(i for i,v in enumerate(report["configurations"]) if v==dict(gamma="spectral_numerical",bias="bias_cap_squared",alpha=.001,method="portfolio"))
        curve=values[1,0,1,2,:,ci,3,2]
        assert math.isclose(sample["minimum_probe_cost_lower"],float(curve.min()),rel_tol=1e-11,abs_tol=1e-14)
        assert math.isclose(float(curve[sample["best_probe_count"]-1]),float(curve.min()),rel_tol=1e-11,abs_tol=1e-14)
        group=aggregates.setdefault(record["network"],dict(high=0,always=np.zeros_like(values),selective=np.zeros_like(values),percase=np.zeros_like(percase),width=np.zeros_like(width)))
        group["high"]+=high
        group["always"]+=high*values
        group["selective"]+=high*selected
        group["percase"]+=high*percase
        group["width"]+=high*width
    for name,g in aggregates.items():
        result=report["families"][name]
        assert result["high_issues"]==g["high"]
        path=args.directory/result["statistics"]
        assert sha256(path.read_bytes()).hexdigest()==result["statistics_sha256"]
        with np.load(path,allow_pickle=False) as arrays:
            for field,key in [("always_cost_min","always"),("selective_cost_min","selective")]:
                normalized=g[key]/g["high"]
                np.testing.assert_allclose(arrays[field],normalized.min(axis=4),rtol=1e-11,atol=1e-14)
                indices=arrays[field.replace("cost_min","minimizer_count")].astype(int)-1
                chosen=np.take_along_axis(normalized,indices[:,:, :, :,None,:,:,:],axis=4).squeeze(4)
                np.testing.assert_allclose(chosen,normalized.min(axis=4),rtol=1e-11,atol=1e-14)
            np.testing.assert_allclose(arrays["percase_count_cost"],g["percase"]/g["high"],rtol=1e-11,atol=1e-14)
            np.testing.assert_allclose(arrays["percase_count_width_cost"],g["width"]/g["high"],rtol=1e-11,atol=1e-14)
        for example in [v for v in report["summary"] if v["network"]==name]:
            l=report["layouts"].index(example["layout"]);p=report["pair_prices"].index(example["paired_price"])
            c=report["calibrations"].index(example["calibration"]);d=report["probe_risks"].index(example["probe_risk"])
            cfg=next(i for i,v in enumerate(report["configurations"]) if v==dict(
                gamma=example["gamma"],bias=example["bias"],alpha=example["source_risk"],method=example["method"]))
            b=report["relative_budgets"].index(example["budget"])
            for key,actual in [("always_lower",(g["always"]/g["high"])[l,p,c,d,:,cfg,b,2].min()),("selective_fixed_count_lower",(g["selective"]/g["high"])[l,p,c,d,:,cfg,b,2].min()),("selective_percase_count_lower",g["percase"][l,p,c,d,cfg,b,2]/g["high"]),("selective_percase_count_width_lower",g["width"][l,p,c,d,cfg,b]/g["high"])]:
                assert math.isclose(example[key],float(actual),rel_tol=1e-11,abs_tol=1e-14)
    source.close()
    audit=dict(status="passed",cases=8,admission_ceilings_replayed=checked,integer_probe_counts=127,
               calibration_constants_replayed=constants.size,
               report_sha256=sha256(report_path.read_bytes()).hexdigest(),
               source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               scope="Conditional numerical ceilings and optimistic acquisition; no actual probe/native/task/energy guarantee")
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    main()
