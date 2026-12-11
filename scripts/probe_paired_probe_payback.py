"""Prescreen paired error/reference observations from saved scalar energies.

No residual directions are invented and no new projection is sampled. Fresh
projection preparation and explicitly unverified reuse scenarios are paid.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from experiment_evidence import source_provenance, save_report
from paired_probe_payback import (
    BUDGETS, COUNTS, ERROR_RISK_FRACTIONS, PREPARATION_LABELS, PREPARATION_USES,
    PRICES, TOTAL_RISKS, acceptance_interval, constants, native_prices,
)


ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/"reports/statistics/2026-12-11-norm-probe-sampling"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    provenance=source_provenance(ROOT,(Path(__file__).name,"paired_probe_payback.py",
        "norm_probe_ceiling.py","experiment_evidence.py","array_evidence_audit.py"))
    args.output.resolve().relative_to(ROOT/"results");args.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((INPUT/"manifest.json").read_text());raw=(INPUT/"evidence.zip").read_bytes()
    assert sha256(raw).hexdigest()==manifest["capsule_sha256"]
    archive=zipfile.ZipFile(io.BytesIO(raw));assert set(archive.namelist())==set(manifest["members"])
    for member,identity in manifest["members"].items():assert sha256(archive.read(member)).hexdigest()==identity
    source=json.loads(archive.read("report.json"));assert source["status"]=="complete"
    assert json.loads(archive.read("audit.json"))["status"]=="passed"
    table=constants()
    report=dict(status="running",scope=__doc__,**provenance,cases=[],families={},
        input_capsule_sha256=manifest["capsule_sha256"],input_report_sha256=manifest["report_sha256"],
        counts=COUNTS,total_risks=TOTAL_RISKS,error_risk_fractions=ERROR_RISK_FRACTIONS,
        relative_budgets=BUDGETS,paired_prices=PRICES,preparation_uses=PREPARATION_USES,
        preparation_labels=PREPARATION_LABELS,calibration_constants=table.tolist(),
        candidate_labels=source["candidate_labels"],moment_kappa=3,
        reused_bank_causal_validity_established=False,zero_preparation_is_unpaid_oracle=True,
        arithmetic_allowances=0,native_arithmetic_or_task_or_energy_validated=False,
        acceptance_probabilities_are_analytic_bounds_not_observations=True,
        risk_budget_is_error_probe_plus_reference_probe=True,
        source_rounding_law_required=False,extra_full_runtime_receiving_gemm_proposed=False)
    families={}
    for parent in source["cases"]:
        with np.load(io.BytesIO(archive.read(parent["statistics"])),allow_pickle=False) as old:
            errors=old["error_squared"].copy();reference=float(old["reference_squared"])
        bounds=np.zeros((4,3,5,4,127,2))
        values=np.full((4,3,5,4,4,3,127,2),np.inf)
        valid=np.zeros((3,5,127),dtype=bool)
        profiles={}
        for r in range(3):
            for split in range(5):
                for c,count in enumerate(COUNTS):
                    lower,upper=table[r,split,c]
                    try:
                        _,_,profile=native_prices(parent["matrix_shape"],count,1.,None)
                    except ValueError:
                        continue
                    profiles[count]=profile
                    valid[r,split,c]=lower>0
                    if not valid[r,split,c]:continue
                    for mode,error in enumerate(errors):
                        for b,budget in enumerate(BUDGETS):
                            bounds[mode,r,split,b,c]=acceptance_interval(float(error),reference,budget,lower,upper,count)
                    for prep,uses in enumerate(PREPARATION_USES):
                        for p,price in enumerate(PRICES):
                            accepted,rejected,_=native_prices(parent["matrix_shape"],count,price,uses)
                            values[:,r,split,:,prep,p,c]=rejected+(accepted-rejected)*bounds[:,r,split,:,c,::-1]
        filename=f"case{parent['index']:02d}.npz"
        np.savez_compressed(args.output/filename,error_squared=errors,reference_squared=reference,
            admission_bounds=bounds,valid_plans=valid,optimal_cost_intervals=values.min(axis=-2),
            minimizing_counts=values.argmin(axis=-2)+1)
        examples=[]
        for mode,label in enumerate(source["candidate_labels"]):
            examples.append(dict(label=label,relative_error=float(np.sqrt(errors[mode]/reference)),
                equal_split_costs=values[mode,0,2,3].min(axis=-2).tolist(),
                best_split_costs=values[mode,0,:,3].min(axis=0).min(axis=-2).tolist(),
                equal_split_count42_admission=bounds[mode,0,2,3,41].tolist()))
        report["cases"].append(dict(index=parent["index"],network=parent["network"],matrix_shape=parent["matrix_shape"],
            input_statistics_sha256=parent["statistics_sha256"],primary_examples=examples,
            native_profiles={str(c):profiles[c] for c in (1,42) if c in profiles},
            statistics=filename,statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest()))
        shape=parent["matrix_shape"];high=shape[0]*((shape[1]+127)//128)*((shape[2]+127)//128)
        f=families.setdefault(parent["network"],dict(high=0,always=np.zeros_like(values),selective=np.zeros_like(values),
            percase=np.zeros_like(values.min(axis=-2))))
        f["high"]+=high;f["always"]+=high*values;f["selective"]+=high*np.minimum(values,1)
        f["percase"]+=high*np.minimum(values,1).min(axis=-2)
        print(json.dumps(dict(case=parent["index"],valid_plans=int(valid.sum()),no_new_measurements=True)),flush=True)
    for name,f in families.items():
        arrays={}
        for policy in ("always","selective"):
            current=f[policy]/f["high"]
            arrays[policy+"_optimal_intervals"]=current.min(axis=-2)
            arrays[policy+"_minimizing_counts"]=current.argmin(axis=-2)+1
        arrays["selective_percase_count_intervals"]=f["percase"]/f["high"]
        filename=name+"-family.npz";np.savez_compressed(args.output/filename,**arrays)
        report["families"][name]=dict(high_issues=f["high"],statistics=filename,
            statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest(),
            equal_split_always=arrays["always_optimal_intervals"][:,0,2,3].tolist(),
            equal_split_selective=arrays["selective_optimal_intervals"][:,0,2,3].tolist(),
            best_split_selective=arrays["selective_optimal_intervals"][:,0,:,3].min(axis=1).tolist())
    archive.close();report["status"]="complete";save_report(args.output/"report.json",report)


if __name__=="__main__":
    main()
