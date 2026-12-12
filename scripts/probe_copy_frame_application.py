"""Apply prepared copy floors to all archived source rows, without new products."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np

from copy_frame_application import source_comparison
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-11-24-activation-rounding/activation-rounding-adjacent-operators-20261124"
SPECTRA = ROOT / "reports/statistics/2026-12-12-copy-frame-floor/evidence.zip"
HASHES = ("b2a08c8b1df66fce285a26b8f41c09232d666bea6ba05e9895f22b3b4bdf2296",
          "d414725790dc02cee85a4d35c60c6a2f03f9e7036921520bc047a040283ab5ed")
SPECTRAL_HASH = "a03268b0eab5d307a01cb9a488dc164fd856a3865fac92ef700ebb26769a468a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "copy_frame_application.py",
        "audit_copy_frame_application.py", "audit_rounding_copy_oracle.py",
        "experiment_evidence.py", "array_evidence_audit.py"))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    compressed = (PARENT / "report.json.gz").read_bytes()
    raw = gzip.decompress(compressed)
    assert (sha256(compressed).hexdigest(), sha256(raw).hexdigest()) == HASHES
    parent = json.loads(raw)
    assert parent["status"] == "complete" and not parent["invalid_cases"]
    operator = parent["operators"][1]
    assert operator["shape_mnk"] == [256, 768, 192]
    assert operator["layer"] == "stages.1.blocks.0.mlp.fc1"
    arrays, inputs = {}, []
    for bits in (4, 8):
        rows = [r for r in operator["records"] if r["bits"] == bits and r["method"] == "nearest"]
        assert len(rows) == 1
        row = rows[0]
        path = PARENT / Path(row["arrays"]).name
        assert sha256(path.read_bytes()).hexdigest() == row["arrays_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            values = archive["source_group_sse"]
            assert values.shape == (256, 6) and values.dtype == np.dtype("float64")
            arrays[bits] = values.tolist()
        inputs.append(dict(path=str(path.relative_to(ROOT)), sha256=row["arrays_sha256"], bits=bits))
    assert sha256(SPECTRA.read_bytes()).hexdigest() == SPECTRAL_HASH
    with zipfile.ZipFile(SPECTRA) as archive:
        spectra = json.loads(archive.read("report.json"))
        assert json.loads(archive.read("audit.json"))["status"] == "passed"
    assert spectra["status"] == "complete" and spectra["case"]["weight"]["shape"] == [768, 192]
    report = dict(status="running", scope=__doc__, **provenance,
                  parent_hashes=HASHES, spectral_sha256=SPECTRAL_HASH, inputs=inputs,
                  operator={key: operator[key] for key in ["model", "layer", "shape_mnk", "operands_sha256"]},
                  variants={}, new_models_or_parameters_or_receiving_products=0,
                  exact_stored_value_comparison_only=True, finite_certificate=False,
                  native_arithmetic_or_task_quality_or_energy_validated=False)
    for variant, record in spectra["variants"].items():
        upper = record["geometry"]["lambda_max"]
        cases = {}
        for copies, key in [(1, "one_copy"), (2, "two_copies")]:
            lower = record["frontier"][key]
            rows = [dict(index=i, **source_comparison(arrays[4][i], arrays[8][i], lower, upper))
                    for i in range(256)]
            cases[str(copies)] = dict(lower=lower, upper=upper, rows=rows,
                                     excluded=sum(item["excluded"] for item in rows))
        report["variants"][variant] = cases
        print(json.dumps(dict(variant=variant, excluded={key: value["excluded"] for key, value in cases.items()})), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
