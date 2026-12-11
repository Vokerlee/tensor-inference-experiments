"""Attribute gate conservatism using saved candidate outputs only.

Actual error and candidate geometry are unpaid offline oracles. All 127
counts are replayed; no parameters, models or new source draws are fetched.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from experiment_evidence import source_provenance, save_report
from norm_gate_attribution import (
    BUDGETS, COMPARISONS, COUNTS, NUMERATORS, OBSERVERS, RISKS,
    admissions, calibrations, costs, geometry, intervals,
)
from norm_probe_sampling import projection_energies


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "reports/statistics/2026-12-11-norm-probe-sampling"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "norm_gate_attribution.py", "norm_probe_sampling.py",
        "norm_probe_ceiling.py", "bf16_probability_counts.py",
        "probe_receiver_witness_headroom.py", "receiver_witness_inputs.py",
        "frozen_affine9_sources.py", "pinned_receiver_inputs.py",
        "bounded_bf16_parameters.py", "experiment_evidence.py", "array_evidence_audit.py",
    ))
    args.output.resolve().relative_to(ROOT/"results")
    args.output.mkdir(parents=True,exist_ok=False)
    manifest = json.loads((INPUT/"manifest.json").read_text())
    raw = (INPUT/"evidence.zip").read_bytes()
    assert sha256(raw).hexdigest()==manifest["capsule_sha256"]
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist())==set(manifest["members"])
    for member, identity in manifest["members"].items():
        assert sha256(archive.read(member)).hexdigest()==identity
    source=json.loads(archive.read("report.json"))
    assert source["status"]=="complete" and json.loads(archive.read("audit.json"))["status"]=="passed"
    report=dict(status="running",scope=__doc__,**provenance,cases=[],families={},
        input_capsule_sha256=manifest["capsule_sha256"],input_report_sha256=manifest["report_sha256"],
        counts=COUNTS,observers=OBSERVERS,numerators=NUMERATORS,risks=RISKS,budgets=BUDGETS,
        candidate_labels=source["candidate_labels"],banks=1024,comparison_count=COMPARISONS,
        confidence_failure=.01,geometry_is_unpaid_full_output_information=True,
        actual_error_is_unpaid_reference_information=True,native_or_task_or_energy_validated=False,
        source_failure_rate_validated=False,new_parameters_or_source_draws=False)
    families={}
    for record in source["cases"]:
        index=record["index"]
        with np.load(io.BytesIO(archive.read(record["statistics"])),allow_pickle=False) as old:
            outputs=old["candidate_outputs"].copy()
            error=old["error_squared"].copy()
            radius=float(old["radius_squared"])
            reference=float(old["reference_squared"])
            result={name:[] for name in ("admissions","admission_intervals","probe_failures",
                "calibration_constants","gram_spectra","numerators_squared","exact_norm_admits",
                "direct_reference_admits","optimal_cost_intervals","optimal_counts","probe_energy_summary")}
            examples=[]; candidate_costs=[]
            for mode,z in enumerate(outputs):
                profile,spectrum=geometry(z)
                np.testing.assert_allclose(profile["energy"],old["output_squared"][mode],rtol=1e-12)
                constants=calibrations(profile)
                energies=projection_energies(z,record["seeds"][mode]["probe_seed"],counts=COUNTS)
                np.testing.assert_allclose(energies[:,np.array(source["counts"])-1],old["probe_energies"][mode],rtol=1e-12)
                numerators=np.array([radius,error[mode]])
                accepted=admissions(energies,numerators,constants)
                confidence=intervals(accepted)
                curve=costs(confidence,record["matrix_shape"])
                candidate_costs.append(curve)
                exact=numerators[:,None]<=((np.array(BUDGETS)/(1+np.array(BUDGETS)))**2*profile["energy"])[None]
                direct=error[mode]<=np.array(BUDGETS)**2*reference
                failures=(energies[:,None,None,:]>profile["energy"]*constants[None]).sum(axis=0)
                for name,value in dict(admissions=accepted,admission_intervals=confidence,
                    probe_failures=failures,calibration_constants=constants,gram_spectra=spectrum,
                    numerators_squared=numerators,exact_norm_admits=exact,direct_reference_admits=direct,
                    optimal_cost_intervals=curve.min(axis=-2),optimal_counts=curve.argmin(axis=-2)+1,
                    probe_energy_summary=np.stack((energies.mean(axis=0),energies.var(axis=0),
                        energies.min(axis=0),energies.max(axis=0)),axis=-1)).items():
                    result[name].append(value)
                example=dict(label=source["candidate_labels"][mode],geometry=profile,
                    radius_to_actual_error=float(np.sqrt(radius/error[mode])) if error[mode] else None,
                    exact_norm_admits=exact.tolist(),direct_reference_admits=direct.tolist(),controls={})
                for n,numerator in enumerate(NUMERATORS):
                    for obs in (1,2):
                        price_curve=curve[n,obs,2,1,1,0]
                        example["controls"][numerator+"/"+OBSERVERS[obs]]=dict(
                            encoded_optimum_interval=price_curve.min(axis=0).tolist(),
                            minimizing_counts=(price_curve.argmin(axis=0)+1).tolist(),
                            count42_admissions=int(accepted[n,obs,2,1,41]),
                            count42_cost_interval=price_curve[41].tolist())
                examples.append(example)
        filename=f"case{index:02d}.npz"
        np.savez_compressed(args.output/filename,**{name:np.stack(value) for name,value in result.items()})
        report["cases"].append(dict(index=index,network=record["network"],matrix_shape=record["matrix_shape"],
            input_statistics_sha256=record["statistics_sha256"],primary_examples=examples,
            statistics=filename,statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest()))
        shape=record["matrix_shape"]; high=shape[0]*((shape[1]+127)//128)*((shape[2]+127)//128)
        current=np.stack(candidate_costs)
        family=families.setdefault(record["network"],dict(high=0,always=np.zeros_like(current),
            selective=np.zeros_like(current),percase=np.zeros_like(current.min(axis=-2))))
        family["high"]+=high; family["always"]+=high*current
        family["selective"]+=high*np.minimum(1,current)
        family["percase"]+=high*np.minimum(1,current).min(axis=-2)
        print(json.dumps(dict(case=index,counts=127,candidates=4,old_controls=True)),flush=True)
    for name,f in families.items():
        arrays={}
        for policy in ("always","selective"):
            value=f[policy]/f["high"]
            arrays[policy+"_optimal_intervals"]=value.min(axis=-2)
            arrays[policy+"_minimizing_counts"]=value.argmin(axis=-2)+1
        arrays["selective_percase_count_intervals"]=f["percase"]/f["high"]
        filename=name+"-family.npz";np.savez_compressed(args.output/filename,**arrays)
        summary=[]
        for n,numerator in enumerate(NUMERATORS):
            for obs in (1,2):
                summary.append(dict(numerator=numerator,observer=OBSERVERS[obs],
                    always=arrays["always_optimal_intervals"][:,n,obs,2,1,1,0].tolist(),
                    selective_fixed_count=arrays["selective_optimal_intervals"][:,n,obs,2,1,1,0].tolist(),
                    selective_percase_count=arrays["selective_percase_count_intervals"][:,n,obs,2,1,1,0].tolist()))
        report["families"][name]=dict(high_issues=f["high"],statistics=filename,
            statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest(),primary_summary=summary)
    archive.close();report["status"]="complete";save_report(args.output/"report.json",report)


if __name__=="__main__":
    main()
