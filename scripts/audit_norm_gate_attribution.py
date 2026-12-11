"""Independent all-count replay and SVD-based offline geometry controls.

No attribution producer or policy helper is imported. Reuse the previously
independent sign-bank replay, while checking the saved nine-count controls.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from audit_norm_probe_sampling import replay_energy


ROOT=Path(__file__).resolve().parents[1]
STATS=ROOT/"reports/statistics"


def checked(name):
    manifest=json.loads((STATS/name/"manifest.json").read_text())
    data=(STATS/name/"evidence.zip").read_bytes()
    assert sha256(data).hexdigest()==manifest["capsule_sha256"]
    z=zipfile.ZipFile(io.BytesIO(data))
    assert set(z.namelist())==set(manifest["members"])
    for member,identity in manifest["members"].items():
        assert sha256(z.read(member)).hexdigest()==identity
    return manifest,z


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    raw=(args.directory/"report.json").read_bytes(); report=json.loads(raw)
    assert report["status"]=="complete" and len(report["cases"])==8
    assert report["counts"]==list(range(1,128)) and report["comparison_count"]==146304
    assert report["observers"]==["hkz_closed","optimized_mgf","geometry_hkz"]
    assert report["numerators"]==["source_radius","actual_error_oracle"]
    assert report["risks"]==[.05,.01,.001] and report["budgets"]==[.02,.05]
    assert report["banks"]==1024 and report["confidence_failure"]==.01
    for name,identity in report["source_sha256"].items():
        assert sha256((ROOT/"scripts"/name).read_bytes()).hexdigest()==identity
    manifest,source_archive=checked("2026-12-11-norm-probe-sampling")
    _,calibration_archive=checked("2026-12-11-norm-probe-ceiling")
    assert report["input_capsule_sha256"]==manifest["capsule_sha256"]
    assert report["input_report_sha256"]==manifest["report_sha256"]
    source=json.loads(source_archive.read("report.json"))
    universal=np.asarray(json.loads(calibration_archive.read("report.json"))["calibration_constants"])
    assert universal.shape==(2,3,127)
    family={}; total_comparisons=0
    margin=math.sqrt(math.log(146304*200)/2048)
    for record,parent in zip(report["cases"],source["cases"],strict=True):
        assert record["index"]==parent["index"] and record["matrix_shape"]==parent["matrix_shape"]
        assert record["input_statistics_sha256"]==parent["statistics_sha256"]
        payload=(args.directory/record["statistics"]).read_bytes()
        assert sha256(payload).hexdigest()==record["statistics_sha256"]
        with np.load(io.BytesIO(payload),allow_pickle=False) as actual, np.load(io.BytesIO(source_archive.read(parent["statistics"])),allow_pickle=False) as old:
            all_costs=[]
            for mode,z in enumerate(old["candidate_outputs"]):
                energy=float(np.square(z).sum())
                squared_singular=np.linalg.svd(z,compute_uv=False)**2
                nu=float(np.square(squared_singular).sum()/energy**2)
                lam=float(squared_singular.max()/energy)
                np.testing.assert_allclose(np.sort(squared_singular),actual["gram_spectra"][mode],rtol=1e-9,atol=energy*1e-12)
                constants=np.empty((3,3,127)); constants[:2]=universal
                for d,risk in enumerate([.05,.01,.001]):
                    tail=math.log(1/risk)
                    for c,count in enumerate(range(1,128)):
                        constants[2,d,c]=min(universal[1,d,c],count+2*math.sqrt(count*nu*tail)+2*lam*tail)
                np.testing.assert_allclose(constants,actual["calibration_constants"][mode],rtol=1e-11)
                energies=replay_energy(z,parent["seeds"][mode]["probe_seed"],list(range(1,128)))
                np.testing.assert_allclose(energies[:,np.array(source["counts"])-1],old["probe_energies"][mode],rtol=1e-11,atol=1e-10)
                summary=np.stack((energies.sum(axis=0)/1024,np.square(energies-energies.mean(axis=0)).sum(axis=0)/1024,
                                  np.min(energies,axis=0),np.max(energies,axis=0)),axis=-1)
                np.testing.assert_allclose(summary,actual["probe_energy_summary"][mode],rtol=1e-10,atol=1e-10)
                numerators=np.array([float(old["radius_squared"]),float(old["error_squared"][mode])])
                np.testing.assert_array_equal(numerators,actual["numerators_squared"][mode])
                rates=np.empty((2,3,3,2,127,3)); admitted=np.empty((2,3,3,2,127),dtype=np.int64)
                for n,numerator in enumerate(numerators):
                    for obs in range(3):
                        for d in range(3):
                            witness=np.sqrt(energies/constants[obs,d])
                            for b,eps in enumerate([.02,.05]):
                                count=(witness>=math.sqrt(numerator)*(1+eps)/eps).sum(axis=0)
                                admitted[n,obs,d,b]=count
                                rate=count/1024
                                rates[n,obs,d,b,:,0]=np.maximum(0,rate-margin)
                                rates[n,obs,d,b,:,1]=rate
                                rates[n,obs,d,b,:,2]=np.minimum(1,rate+margin)
                np.testing.assert_array_equal(admitted,actual["admissions"][mode]);total_comparisons+=admitted.size
                np.testing.assert_allclose(rates,actual["admission_intervals"][mode],rtol=1e-12,atol=1e-12)
                failure=(energies[:,None,None,:]/constants[None]>energy).sum(axis=0)
                np.testing.assert_array_equal(failure,actual["probe_failures"][mode])
                exact=np.array([[math.sqrt(n)<=eps/(1+eps)*math.sqrt(energy) for eps in [.02,.05]] for n in numerators])
                direct=np.array([numerators[1]<=eps**2*float(old["reference_squared"]) for eps in [.02,.05]])
                np.testing.assert_array_equal(exact,actual["exact_norm_admits"][mode])
                np.testing.assert_array_equal(direct,actual["direct_reference_admits"][mode])
                rows,k,columns=record["matrix_shape"]
                high=rows*math.ceil(k/128)*math.ceil(columns/128); first=rows*math.ceil(k/256)
                planes=1
                while 127*(256**planes-1)//255<127*columns:planes+=1
                cost=np.full((2,3,3,2,2,3,127,3),np.inf)
                for layout in range(2):
                    for c,count in enumerate(range(1,128)):
                        slots=count*(1 if layout==0 else planes)
                        if slots>=128:continue
                        accept=first*math.ceil((columns+slots)/128)/high
                        for p,price in enumerate([1.,1.25,1.5]):
                            reject=price+first/high
                            for side,rate_side in enumerate([2,1,0]):
                                probability=rates[...,c,rate_side]
                                cost[:,:,:,:,layout,p,c,side]=probability*accept+(1-probability)*reject
                np.testing.assert_allclose(cost.min(axis=-2),actual["optimal_cost_intervals"][mode],rtol=1e-12,atol=1e-12)
                # Different algebra can change the minimizer at a tie. Verify
                # every reported count attains the independently replayed minimum.
                chosen=actual["optimal_counts"][mode]-1
                selected=np.take_along_axis(cost,chosen[...,None,:],axis=-2).squeeze(axis=-2)
                np.testing.assert_allclose(selected,cost.min(axis=-2),rtol=1e-12,atol=1e-12)
                example=record["primary_examples"][mode]
                np.testing.assert_allclose([energy,nu,lam],[example["geometry"][n] for n in ["energy","nu","largest_fraction"]],rtol=1e-10)
                np.testing.assert_array_equal(example["exact_norm_admits"],exact)
                np.testing.assert_array_equal(example["direct_reference_admits"],direct)
                assert math.isclose(example["radius_to_actual_error"],math.sqrt(numerators[0]/numerators[1]),rel_tol=1e-12)
                for n,numerator in enumerate(report["numerators"]):
                    for obs in [1,2]:
                        e=example["controls"][numerator+"/"+report["observers"][obs]];curve=cost[n,obs,2,1,1,0]
                        np.testing.assert_allclose(e["encoded_optimum_interval"],curve.min(axis=0),rtol=1e-12,atol=1e-12)
                        np.testing.assert_allclose(e["count42_cost_interval"],curve[41],rtol=1e-12,atol=1e-12)
                        assert e["count42_admissions"]==int(admitted[n,obs,2,1,41])
                        for side,c in enumerate(e["minimizing_counts"]):
                            assert math.isclose(curve[c-1,side],float(curve[:,side].min()),rel_tol=1e-12,abs_tol=1e-12)
                all_costs.append(cost)
        value=np.stack(all_costs)
        f=family.setdefault(record["network"],dict(high=0,always=np.zeros_like(value),selective=np.zeros_like(value),percase=np.zeros_like(value.min(axis=-2))))
        f["high"]+=high;f["always"]+=high*value;f["selective"]+=high*np.minimum(value,1);f["percase"]+=high*np.minimum(value,1).min(axis=-2)
    for name,f in family.items():
        record=report["families"][name];assert record["high_issues"]==f["high"]
        data=(args.directory/record["statistics"]).read_bytes();assert sha256(data).hexdigest()==record["statistics_sha256"]
        with np.load(io.BytesIO(data),allow_pickle=False) as actual:
            for policy in ["always","selective"]:
                cost=f[policy]/f["high"]
                np.testing.assert_allclose(cost.min(axis=-2),actual[policy+"_optimal_intervals"],rtol=1e-12,atol=1e-12)
                selected=np.take_along_axis(cost,(actual[policy+"_minimizing_counts"]-1)[...,None,:],axis=-2).squeeze(axis=-2)
                np.testing.assert_allclose(selected,cost.min(axis=-2),rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(f["percase"]/f["high"],actual["selective_percase_count_intervals"],rtol=1e-12,atol=1e-12)
            for e in record["primary_summary"]:
                n=report["numerators"].index(e["numerator"]);obs=report["observers"].index(e["observer"])
                for policy in ["always","selective"]:
                    key="always" if policy=="always" else "selective_fixed_count"
                    np.testing.assert_allclose(e[key],actual[policy+"_optimal_intervals"][:,n,obs,2,1,1,0],rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(e["selective_percase_count"],actual["selective_percase_count_intervals"][:,n,obs,2,1,1,0],rtol=1e-12,atol=1e-12)
    assert total_comparisons==146304
    result=dict(status="passed",cases=8,candidates=32,admission_counts_replayed=total_comparisons,
        projection_energy_values_replayed=4161536,old_selected_energy_controls=294912,
        report_sha256=sha256(raw).hexdigest(),source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Conditional all-count attribution with unpaid geometry/error oracles; no runtime/task/energy guarantee")
    (args.directory/"audit.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
