"""Independently replay candidates, actual sign energies and paid admission.

No producer, sampling, quantization or policy helper is imported. Source grids
use scalar logarithms; finite counts use two floors rather than BF16 bit shifts.
Shared components only load hash-bound remote parameter bytes.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from bounded_remote_parameters import cached_tensor


ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "reports/statistics"


def load(name):
    manifest = json.loads((STATS/name/"manifest.json").read_text())
    raw = (STATS/name/"evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"]
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert set(z.namelist()) == set(manifest["members"])
    for member, identity in manifest["members"].items():
        assert sha256(z.read(member)).hexdigest() == identity
    return manifest, z


def source_and_words(raw):
    bits = raw.astype("<f4").view("<u4")
    hi, lo = bits >> 16, bits & 65535
    hi = hi + ((lo > 32768) | ((lo == 32768) & ((hi & 1) != 0)))
    return (hi.astype("<u4") << 16).view("<f4").astype(np.float64)


def reconstruct(values, seed=None, *, source=False):
    result = np.empty_like(values)
    generator = None if seed is None else np.random.Generator(np.random.PCG64(seed))
    for first in range(0, values.shape[1], 256):
        block = values[:, first:first+256].astype(np.float64)
        maxima = np.max(np.abs(block), axis=1) if source else [np.max(np.abs(block))]
        exponents = np.array([math.ceil(math.log2(float(v)/127)) if v else 0 for v in maxima])
        scale = np.exp2(exponents)[:,None]
        scaled = block/scale
        if generator is None:
            codes = np.rint(scaled)
        else:
            lower = np.floor(scaled)
            counts = (np.floor(block * (256/scale)) - 256 * lower).astype(np.int16)
            assert np.all((counts>=0)&(counts<256))
            coins = generator.integers(0,256,size=block.shape,dtype=np.uint16)
            codes = lower + (coins < counts)
        assert np.abs(codes).max() <= 127
        result[:,first:first+256] = codes*scale
    return result


def replay_energy(output, seed, counts):
    rng = np.random.Generator(np.random.PCG64(seed))
    result = np.empty((1024,len(counts)))
    for first in range(0,1024,16):
        signs = rng.integers(0,2,size=(16,127,output.shape[1]),dtype=np.int8)
        signs = (2*signs-1).astype(np.float64)
        # Reverse the product and reduce each selected prefix independently.
        projected = (signs.reshape(-1,output.shape[1]) @ output.T).reshape(16,127,len(output))
        square = np.einsum("bsm,bsm->bs",projected,projected)
        for column, count in enumerate(counts):
            result[first:first+16,column] = np.add.reduce(square[:,:count],axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--transient-cache",type=Path,required=True)
    args = parser.parse_args()
    raw_report=(args.directory/"report.json").read_bytes(); report=json.loads(raw_report)
    assert report["status"]=="complete" and len(report["cases"])==8
    assert report["counts"]==[1,8,16,24,32,42,63,96,127] and report["banks"]==1024
    assert report["budgets"]==[.02,.05] and report["sampled_source_draws_per_case"]==3
    assert report["simultaneous_comparisons"]==3456 and report["confidence_failure"]==.01
    assert report["probe_batch"]==16 and report["rne_source_certificate"] is False
    for name, identity in report["source_sha256"].items():
        assert sha256((ROOT/"scripts"/name).read_bytes()).hexdigest()==identity
    inputs, iz=load("2026-12-11-full-output-inputs")
    prior_manifest, pz=load("2026-12-11-full-output-opportunity")
    ceiling_manifest, cz=load("2026-12-11-norm-probe-ceiling")
    assert inputs["capsule_sha256"]==report["input_capsule_sha256"]
    assert prior_manifest["capsule_sha256"]==report["prior_capsule_sha256"]
    assert ceiling_manifest["capsule_sha256"]==report["ceiling_capsule_sha256"]
    prior=json.loads(pz.read("report.json")); ceiling=json.loads(cz.read("report.json"))
    counts=report["counts"]; config=prior["configurations"].index(report["source_configuration"])
    constants=np.asarray(ceiling["calibration_constants"])[:,:,np.array(counts)-1]
    np.testing.assert_array_equal(constants,report["calibration_constants"])
    # Reuse the producer's transient bytes, bound to the previously audited
    # immutable payload receipts; no second download or replacement directory.
    parameters=prior["parameters"]
    assert report["parameters"]==parameters
    cache,families={},{}
    margin=math.sqrt(-math.log(.01/(2*3456))/(2*1024))
    for record,spec in zip(report["cases"],inputs["cases"],strict=True):
        index=spec["index"]; assert record["index"]==index
        x=source_and_words(np.load(io.BytesIO(iz.read(spec["source"])),allow_pickle=False))
        wi=spec["weight_index"]
        if wi not in cache:
            ws=inputs["weight_selection"]["cases"][wi]
            w=cached_tensor(args.transient_cache,ws,parameters["cases"][wi],"weight")
            cache[wi]=reconstruct(w.reshape(w.shape[0],-1))
        w=cache[wi]; y=x@w.T
        assert sha256(w.tobytes()).hexdigest()==record["fixed_weight_identity"]["sha256"]
        data=(args.directory/record["statistics"]).read_bytes()
        assert sha256(data).hexdigest()==record["statistics_sha256"]
        with np.load(io.BytesIO(data),allow_pickle=False) as a, np.load(io.BytesIO(pz.read(prior["cases"][index]["statistics"])),allow_pickle=False) as old:
            radius=float(old["cohort_radii_squared"][config,2]); assert radius==float(a["radius_squared"])
            np.testing.assert_allclose(np.square(y).sum(axis=1),old["reference_squared"],rtol=1e-12)
            energies=[]; errors=[]; totals=[]
            for mode,seed in enumerate(record["seeds"]):
                assert seed["source_seed"]==(None if mode==0 else 112000+100*index+mode)
                assert seed["probe_seed"]==912000+100*index+mode
                q=reconstruct(x,seed["source_seed"],source=True); z=q@w.T
                np.testing.assert_allclose(z,a["candidate_outputs"][mode],rtol=1e-12,atol=1e-12)
                if mode==0:
                    np.testing.assert_allclose(np.square((q-x)@w.T).sum(axis=1),old["rne_error_squared"][2],rtol=1e-11)
                errors.append(np.square(z-y).sum()); totals.append(np.square(z).sum())
                energies.append(replay_energy(z,seed["probe_seed"],counts))
            energies=np.stack(energies); totals=np.array(totals)
            np.testing.assert_allclose(energies,a["probe_energies"],rtol=1e-11,atol=1e-10)
            np.testing.assert_allclose(errors,a["error_squared"],rtol=1e-11)
            np.testing.assert_allclose(totals,a["output_squared"],rtol=1e-12)
            assert math.isclose(float(a["reference_squared"]),float(np.square(y).sum()),rel_tol=1e-12)
            witness=np.sqrt(energies[:,:,None,None,None,:]/constants[None,None,:,:,None,:])
            required=math.sqrt(radius)*(1+np.array([.02,.05]))/np.array([.02,.05])
            admitted=(witness>=required[None,None,None,None,:,None]).sum(axis=1)
            np.testing.assert_array_equal(admitted,a["admissions"])
            failure=(energies[:,:,None,None,:]/constants[None,None]>totals[:,None,None,None,None]).sum(axis=1)
            np.testing.assert_array_equal(failure,a["probe_failures"])
            rates=admitted/1024; low=np.clip(rates-margin,0,1); high=np.clip(rates+margin,0,1)
            np.testing.assert_allclose(low,a["admission_ci_lower"],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(high,a["admission_ci_upper"],rtol=1e-12,atol=1e-12)
            high_demand=len(x)*math.ceil(len(w)/128)*math.ceil(x.shape[1]/128)
            low_group=len(x)*math.ceil(x.shape[1]/256)
            cost=np.full_like(a["cost_intervals"],np.nan); valid=np.zeros((2,9),dtype=bool)
            planes=1
            while 127*(256**planes-1)//255<127*len(w): planes+=1
            for layout in range(2):
                for c,s in enumerate(counts):
                    slots=s*(1 if layout==0 else planes); valid[layout,c]=slots<128
                    if not valid[layout,c]: continue
                    accept=low_group*math.ceil((len(w)+slots)/128)/high_demand
                    for p,price in enumerate([1.,1.25,1.5]):
                        reject=price+low_group/high_demand
                        for side,rate in enumerate([high,rates,low]):
                            cost[:,layout,p,:,:,:,c,side]=(1-rate[...,c])*reject+rate[...,c]*accept
            np.testing.assert_array_equal(valid,a["valid_plans"])
            np.testing.assert_allclose(cost,a["cost_intervals"],rtol=1e-12,atol=1e-12,equal_nan=True)
            for mode,e in enumerate(record["primary_examples"]):
                assert e["admitted"]==int(admitted[mode,1,2,1,5])
                np.testing.assert_allclose(e["rate_interval"],[low[mode,1,2,1,5],high[mode,1,2,1,5]])
                np.testing.assert_allclose(e["encoded_cost_interval"],cost[mode,1,0,1,2,1,5])
                assert math.isclose(e["relative_error"],math.sqrt(errors[mode]/np.square(y).sum()),rel_tol=1e-11)
            f=families.setdefault(record["network"],dict(high=0,always=np.zeros_like(cost),selective=np.zeros_like(cost)))
            f["high"]+=high_demand; f["always"]+=high_demand*cost; f["selective"]+=high_demand*np.minimum(cost,1)
    for name,f in families.items():
        record=report["families"][name]; assert record["high_issues"]==f["high"]
        raw=(args.directory/record["statistics"]).read_bytes(); assert sha256(raw).hexdigest()==record["statistics_sha256"]
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            for policy in ["always","selective"]:
                value=f[policy]/f["high"]
                np.testing.assert_allclose(value,a[policy+"_cost_intervals"],equal_nan=True)
                np.testing.assert_allclose(value[:,1,0,1,2,1,5],record["primary_"+policy])
    result=dict(status="passed",cases=8,candidates=32,banks=32768,selected_energy_values=294912,
        report_sha256=sha256(raw_report).hexdigest(),source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Conditional empirical probes and simultaneous intervals; not source-risk/native/final-task/energy validation")
    (args.directory/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
