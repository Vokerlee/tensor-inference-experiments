"""Offline copy-capacity ceiling on every corrected archived rounding case."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiment_evidence import save_report, source_provenance
from rounding_copy_oracle import logical_storage, score_lattice, select_copies


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-11-24-activation-rounding/activation-rounding-adjacent-operators-20261124"
PARENT_HASHES = ("b2a08c8b1df66fce285a26b8f41c09232d666bea6ba05e9895f22b3b4bdf2296",
                 "d414725790dc02cee85a4d35c60c6a2f03f9e7036921520bc047a040283ab5ed")
POOL = [0, 1, 2, 4]
CAPACITIES = [1, 2, 4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    payload = (PARENT / "report.json.gz").read_bytes()
    raw = gzip.decompress(payload)
    assert (sha256(payload).hexdigest(), sha256(raw).hexdigest()) == PARENT_HASHES
    parent = json.loads(raw)
    assert parent["status"] == "complete" and not parent["invalid_cases"]
    assert len(parent["operators"]) == 12
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "rounding_copy_oracle.py",
                                            "audit_rounding_copy_oracle.py", "experiment_evidence.py")),
                  parent_hashes=PARENT_HASHES, pool=POOL, capacities=CAPACITIES,
                  operators=[], numerical_scope="exact sums of stored FP64 panel SSE scores",
                  runtime_selector=False, new_products=0, new_models_or_parameters=0,
                  native_arithmetic_or_task_quality_or_energy_validated=False,
                  nominal_method_slots=True)
    input_bytes = 0
    for index, operator in enumerate(parent["operators"]):
        m, n, k = operator["shape_mnk"]
        panels = (n + 127) // 128
        tables, inputs = [], []
        for bits in (4, 8):
            for rank in [*POOL, 32]:
                selected = [r for r in operator["records"] if r["bits"] == bits
                            and r["method"] == ("nearest" if rank == 0 else "proxy")
                            and r.get("rank", 0) == rank]
                assert len(selected) == 1
                row = selected[0]
                path = PARENT / Path(row["arrays"]).name
                data = path.read_bytes()
                input_bytes += len(data)
                assert input_bytes <= 64 * 1024**2
                assert sha256(data).hexdigest() == row["arrays_sha256"]
                with np.load(path, allow_pickle=False) as archive:
                    scores = archive["output_tile_receiving_sse"]
                    assert scores.dtype == np.dtype("float64") and scores.shape == (m, panels)
                    tables.append(scores.tolist())
                inputs.append(dict(path=str(path.relative_to(ROOT)), sha256=row["arrays_sha256"],
                                   bits=bits, rank=rank))
        exponent, values = score_lattice(tables)
        record = dict(index=index, model=operator["model"], layer=operator["layer"],
                      shape_mnk=[m, n, k], operands_sha256=operator["operands_sha256"],
                      unit_exponent=exponent, inputs=inputs, bits={})
        for offset, bits in [(0, 4), (5, 8)]:
            rows = []
            for source_row in range(m):
                scores = [values[offset+j][source_row] for j in range(len(POOL))]
                plans = {}
                for capacity in CAPACITIES:
                    plan = select_copies(scores, capacity)
                    plan["storage"] = logical_storage(k, panels, bits, len(plan["subset"]))
                    plans[str(capacity)] = plan
                rows.append(dict(index=source_row, nearest=sum(scores[0]),
                                 rank32=sum(values[offset+4][source_row]),
                                 reference8=sum(values[5][source_row]), plans=plans))
            aggregate = [[sum(values[offset+j][r][p] for r in range(m)) for p in range(panels)]
                         for j in range(len(POOL))]
            record["bits"][str(bits)] = dict(rows=rows, cohort_fixed_routes={
                str(capacity): select_copies(aggregate, capacity) for capacity in CAPACITIES})
        report["operators"].append(record)
        save_report(args.output / "report.json", report)
        print(json.dumps(dict(index=index, model=operator["model"], layer=operator["layer"], rows=m, panels=panels)), flush=True)
    report.update(status="complete", input_npz_bytes=input_bytes,
                  source_row_bit_cases=sum(len(o["bits"]["4"]["rows"])*2 for o in report["operators"]))
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
