"""Exact degree-budget screen on stored quadratic forms, not forward inference.

Parent matrices are OUTPUT Grams WW^T. Their reuse here concerns adjoint-domain
geometry / given quadratic forms, NOT the original forward error W^T W.
No original parameters, neural calls or new quantization trajectories are used.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from experiment_evidence import save_report, source_provenance
from sparse_correlation_screen import integer_symmetric, observer_matrix, profile


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-10-receiver-witness"
PARENT_SHA = "43f7913471f607b77e805f56d5cd95dd26fa39e070ef0503168da7646b6571e4"
PREFIX = "results/receiver-witness-headroom-20261210/"


def synthetic():
    h = np.ones((1, 1), dtype=np.int64)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    w = np.concatenate((h, h))
    gram = w @ w.T
    u = np.concatenate((np.ones(64, dtype=np.int64), -np.ones(64, dtype=np.int64)))
    ra, rb = np.concatenate((u, u)), np.concatenate((u, -u))
    x = np.float32(0.75) - np.stack((ra, rb)).astype(np.float32) / np.float32(256)
    assert not np.any(x.view(np.uint32) & 65535)
    assert np.all(np.rint(x / np.float32(0.125)) == 6)
    assert np.all((x.max(axis=1) / 7 > 1 / 16) & (x.max(axis=1) / 7 <= 1 / 8))
    for first in (0, 128):
        assert np.array_equal(np.sort(x[0, first:first + 128]), np.sort(x[1, first:first + 128]))
    coarse = np.full((2, 256), np.float32(0.75)) @ w.astype(np.float32)
    reference = x @ w.astype(np.float32)
    assert np.array_equal(coarse[0], coarse[1])
    error_squared = np.square((coarse - reference).astype(float)).sum(axis=1)
    reference_squared = np.square(reference.astype(float)).sum(axis=1)
    assert list(error_squared) == [1, 0] and list(reference_squared) == [36865, 36864]
    edges = [(i, i + 128) for i in range(128)]
    observed = np.asarray(observer_matrix(gram.tolist(), edges), dtype=np.int64)
    assert np.array_equal(observed, gram)
    table = profile(gram.tolist())
    assert table["first_degree_not_excluded"] == 1
    return dict(scope="Constructed dense K256/N128 BF16-source witness only",
                source_words_sha256=sha256(x.tobytes()).hexdigest(),
                weight_sha256=sha256(w.astype("<i8").tobytes()).hexdigest(),
                budget="1/256", error_squared=list(map(int, error_squared)),
                reference_squared=list(map(int, reference_squared)),
                scalar_squared_bound=table["scalar_bound_squared"],
                sparse_matching_exact=True, correlations_per_row=128,
                first_degree_not_excluded=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__,
                  **source_provenance(ROOT, (Path(__file__).name, "sparse_correlation_screen.py",
                                            "experiment_evidence.py", "array_evidence_audit.py")),
                  parent=PARENT, parent_sha256=PARENT_SHA, cases=[], forms=[],
                  original_forward_or_neural_quality_or_native_energy_validated=False,
                  represented_form="Exact symmetric part of the stored binary64 Gram entries")
    save_report(args.output / "report.json", report)
    folder = ROOT / "reports/statistics" / PARENT
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA
    seen = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
        parent = json.loads(archive.read(PREFIX + "report.json"))
        assert parent["status"] == "complete" and len(parent["cases"]) == 20
        for i, old in enumerate(parent["cases"]):
            npz = archive.read(PREFIX + old["statistics"])
            assert sha256(npz).hexdigest() == old["statistics_sha256"]
            with zipfile.ZipFile(io.BytesIO(npz)) as inner:
                raw_gram = inner.read("gram.npy")
            digest = sha256(raw_gram).hexdigest()
            if digest not in seen:
                with np.load(io.BytesIO(npz), allow_pickle=False) as arrays:
                    values = arrays["gram"]
                assert values.shape == (128, 128)
                integers, unit = integer_symmetric(values)
                fields = profile(integers)
                seen[digest] = len(report["forms"])
                report["forms"].append(dict(index=seen[digest], raw_gram_sha256=digest,
                    unit=str(unit), raw_symmetric=bool(np.array_equal(values, values.T)), **fields))
            report["cases"].append(dict(index=i, network=old["network"],
                selected_matrix_shape=old["selected_matrix_shape"], form=seen[digest],
                original_role="Output Gram of original N128 receiver; now a given quadratic form"))
    assert len(report["forms"]) == 10
    report["synthetic"] = synthetic()
    report.update(status="complete", case_aliases=20, distinct_forms=10, degree_decisions=1280)
    save_report(args.output / "report.json", report)
    print(json.dumps({"first_not_excluded": [r["first_degree_not_excluded"] for r in report["forms"]],
                      "synthetic": report["synthetic"]}), flush=True)


if __name__ == "__main__":
    main()
