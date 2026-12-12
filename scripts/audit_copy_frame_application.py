"""Independent NPY word/integer-unit replay of every strict exclusion sign."""

import argparse
import ast
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import zipfile

from audit_rounding_copy_oracle import integer_scores
from experiment_evidence import save_report


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-11-24-activation-rounding/activation-rounding-adjacent-operators-20261124"
HASHES = ("b2a08c8b1df66fce285a26b8f41c09232d666bea6ba05e9895f22b3b4bdf2296",
          "d414725790dc02cee85a4d35c60c6a2f03f9e7036921520bc047a040283ab5ed")


def source_words(path):
    with zipfile.ZipFile(path) as archive:
        with archive.open("source_group_sse.npy") as stream:
            assert stream.read(6) == b"\x93NUMPY"
            major, _ = stream.read(2)
            assert major in (1, 2)
            size = struct.unpack("<H" if major == 1 else "<I", stream.read(2 if major == 1 else 4))[0]
            header = ast.literal_eval(stream.read(size).decode())
            assert header == dict(descr="<f8", fortran_order=False, shape=(256, 6))
            raw = stream.read()
    assert len(raw) == 256 * 6 * 8
    values = [value[0] for value in struct.iter_unpack("<d", raw)]
    return [values[first:first + 6] for first in range(0, len(values), 6)]


def pair(value, power):
    numerator, denominator = (value << power, 1) if power >= 0 else (value, 1 << -power)
    divisor = math.gcd(numerator, denominator)
    return [numerator // divisor, denominator // divisor]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.output / "report.json").read_text())
    assert report["status"] == "complete" and report["exact_stored_value_comparison_only"]
    assert not report["finite_certificate"] and report["new_models_or_parameters_or_receiving_products"] == 0
    assert not report["native_arithmetic_or_task_quality_or_energy_validated"]
    data = (PARENT / "report.json.gz").read_bytes()
    raw = gzip.decompress(data)
    assert (sha256(data).hexdigest(), sha256(raw).hexdigest()) == HASHES
    assert report["parent_hashes"] == list(HASHES)
    operator = json.loads(raw)["operators"][1]
    assert report["operator"] == {key: operator[key] for key in ["model", "layer", "shape_mnk", "operands_sha256"]}
    assert len(report["inputs"]) == 2
    arrays = []
    for selected, bits in zip(report["inputs"], (4, 8), strict=True):
        old = [row for row in operator["records"] if row["bits"] == bits and row["method"] == "nearest"]
        assert len(old) == 1 and selected["bits"] == bits
        path = PARENT / Path(old[0]["arrays"]).name
        assert selected["path"] == str(path.relative_to(ROOT))
        assert selected["sha256"] == old[0]["arrays_sha256"] == sha256(path.read_bytes()).hexdigest()
        arrays.append(source_words(path))
    spectral = ROOT / "reports/statistics/2026-12-12-copy-frame-floor/evidence.zip"
    assert report["spectral_sha256"] == sha256(spectral.read_bytes()).hexdigest() == "a03268b0eab5d307a01cb9a488dc164fd856a3865fac92ef700ebb26769a468a"
    with zipfile.ZipFile(spectral) as archive:
        spectra = json.loads(archive.read("report.json"))
        assert json.loads(archive.read("audit.json"))["status"] == "passed"
    assert set(report["variants"]) == {"checkpoint", "pot_w8"}
    summary = {}
    for name, reference in spectra["variants"].items():
        constants = [[reference["frontier"]["one_copy"], reference["frontier"]["two_copies"], reference["geometry"]["lambda_max"]]]
        unit, values = integer_scores([*arrays, constants])
        low, high, coefficients = values
        a1, a2, upper = coefficients[0]
        assert set(report["variants"][name]) == {"1", "2"}
        counts = {}
        for copies, lower, original_lower in [(1, a1, constants[0][0]), (2, a2, constants[0][1])]:
            record = report["variants"][name][str(copies)]
            assert record["lower"] == original_lower and record["upper"] == constants[0][2]
            assert len(record["rows"]) == 256
            count = 0
            for i, row in enumerate(record["rows"]):
                lhs, rhs = sum(low[i]), sum(high[i])
                delta = lower * lhs - upper * rhs
                assert row == dict(index=i, low=pair(lhs, unit), high=pair(rhs, unit),
                                   margin=pair(delta, 2 * unit), excluded=delta > 0)
                count += delta > 0
            assert record["excluded"] == count
            counts[str(copies)] = count
        summary[name] = counts
    for name, digest in report["source_sha256"].items():
        assert Path(name).name == name and sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    audit = dict(status="passed", scope=__doc__, source_rows=256, strict_signs=1024, excluded=summary,
                 original_spectra_remain_numerical=True, finite_certificate=False)
    save_report(args.output / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
