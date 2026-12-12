"""Independent exact replay using Fraction decoding and literal integer loops.

No core/producer imports. Verifies the stored quadratic forms and a constructed
BF16 witness, not physical forward-GEMM or end-to-end network behavior.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENT_SHA = "43f7913471f607b77e805f56d5cd95dd26fa39e070ef0503168da7646b6571e4"
PREFIX = "results/receiver-witness-headroom-20261210/"


def witness(record):
    u = [1] * 64 + [-1] * 64
    signs = [u + u, u + [-v for v in u]]
    source = [[F(3, 4) - F(value, 256) for value in row] for row in signs]
    source_bytes = b"".join(struct.pack("<f", float(x)) for row in source for x in row)
    assert sha256(source_bytes).hexdigest() == record["source_words_sha256"]
    assert all(int.from_bytes(source_bytes[i:i + 4], "little") & 65535 == 0
               for i in range(0, len(source_bytes), 4))
    assert all(abs(x * 8 - 6) < F(1, 2) for row in source for x in row)
    for first in (0, 128):
        assert sorted(source[0][first:first + 128]) == sorted(source[1][first:first + 128])
    weights = [[1 if ((i % 128) & j).bit_count() % 2 == 0 else -1 for j in range(128)]
               for i in range(256)]
    encoded = b"".join(struct.pack("<q", x) for row in weights for x in row)
    assert sha256(encoded).hexdigest() == record["weight_sha256"]
    coarse = [F(3, 4) * sum(row[j] for row in weights) for j in range(128)]
    references = [[sum((x * weights[i][j] for i, x in enumerate(row)), F()) for j in range(128)]
                  for row in source]
    errors = [sum((a - b) ** 2 for a, b in zip(coarse, row, strict=True)) for row in references]
    norms = [sum(x * x for x in row) for row in references]
    assert errors == record["error_squared"] == [1, 0]
    assert norms == record["reference_squared"] == [36865, 36864]
    assert errors[0] > F(record["budget"]) ** 2 * norms[0] and errors[1] == 0
    assert record["scalar_squared_bound"] == "65536"
    assert record["sparse_matching_exact"] and record["correlations_per_row"] == 128
    assert record["first_degree_not_excluded"] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parent_sha256"] == PARENT_SHA
    assert report["original_forward_or_neural_quality_or_native_energy_validated"] is False
    assert report["case_aliases"] == len(report["cases"]) == 20
    assert report["distinct_forms"] == len(report["forms"]) == 10
    assert report["degree_decisions"] == 1280
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    folder = ROOT / "reports/statistics/2026-12-10-receiver-witness"
    parent_bytes = (folder / "evidence.zip").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert sha256(parent_bytes).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA
    seen = {}
    with zipfile.ZipFile(io.BytesIO(parent_bytes)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
        parent = json.loads(archive.read(PREFIX + "report.json"))
        for i, (old, case) in enumerate(zip(parent["cases"], report["cases"], strict=True)):
            assert case["index"] == i and case["network"] == old["network"]
            assert case["selected_matrix_shape"] == old["selected_matrix_shape"]
            raw_npz = archive.read(PREFIX + old["statistics"])
            assert sha256(raw_npz).hexdigest() == old["statistics_sha256"]
            with zipfile.ZipFile(io.BytesIO(raw_npz)) as inner:
                digest = sha256(inner.read("gram.npy")).hexdigest()
            if digest not in seen:
                seen[digest] = len(seen)
                form = report["forms"][seen[digest]]
                assert form["index"] == seen[digest] and form["raw_gram_sha256"] == digest
                with np.load(io.BytesIO(raw_npz), allow_pickle=False) as arrays:
                    values = arrays["gram"]
                assert values.dtype == np.float64 and values.shape == (128, 128)
                assert form["raw_symmetric"] == bool(np.array_equal(values, values.T))
                unit = F(form["unit"])
                assert unit > 0
                fractions = [[(F(float(values[a, b])) + F(float(values[b, a]))) / (2 * unit)
                              for b in range(128)] for a in range(128)]
                assert all(x.denominator == 1 for row in fractions for x in row)
                g = [[x.numerator for x in row] for row in fractions]
                assert form["dimension"] == 128
                diag, totals, prefixes = [], [], []
                for a, row in enumerate(g):
                    magnitudes = sorted((abs(row[b]) for b in range(128) if a != b), reverse=True)
                    diag.append(str(row[a]))
                    prefixes.append([str(sum(magnitudes[:d])) for d in range(128)])
                    totals.append(str(sum(magnitudes)))
                assert form["diagonal"] == diag
                assert form["offdiagonal_absolute_sums"] == totals
                assert form["top_edge_prefixes"] == prefixes
                squared_rows = [sum(abs(sum(x * y for x, y in zip(row, other, strict=True)))
                                    for other in g) for row in g]
                b2 = max(squared_rows)
                assert form["scalar_bound_squared"] == str(b2)
                lower = [min(int(diag[a]) + int(totals[a]) - 2 * int(prefixes[a][d])
                             for a in range(128)) for d in range(128)]
                dominated = [v >= 0 and v * v >= b2 for v in lower]
                assert form["class_lower"] == list(map(str, lower))
                assert form["dominated"] == dominated
                assert form["first_degree_not_excluded"] == next((d for d, yes in enumerate(dominated) if not yes), None)
            assert case["form"] == seen[digest]
    assert len(seen) == 10
    witness(report["synthetic"])
    audit = dict(status="passed", forms=10, case_aliases=20, degree_decisions=1280,
                 synthetic_dense_bf16_witness=True, report_sha256=sha256(raw_report).hexdigest(),
                 auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Given stored quadratic forms / adjoint geometry, not original forward inference")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
