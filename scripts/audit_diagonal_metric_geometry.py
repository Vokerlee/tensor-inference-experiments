"""Independent numerical metrics and Python-integer variational witness replay.

No numerical producer, parameter reader, metric or certificate imports.
The exact targets are checked using fractions from raw integer products;
approximate inverse accuracy is not a premise of the exclusion.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import zipfile

import numpy as np


TARGETS = (2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096)


def dyad(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def rational(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


def weight_from_bytes(cache, case, receipt):
    record = receipt["tensors"]["weight"]
    raw = (cache / record["filename"]).read_bytes()
    assert len(raw) == record["bytes"] and sha256(raw).hexdigest() == record["sha256"]
    entry = case["weight"]
    if entry["dtype"] == "F32":
        data = np.frombuffer(raw, "<f4")
    else:
        assert entry["dtype"] == "BF16"
        data = (np.frombuffer(raw, "<u2").astype("<u4") * np.uint32(65536)).view("<f4")
    return data.astype(np.float64).reshape(entry["shape"][0], -1)


def reconstruct(weight, exponents):
    codes = np.empty(weight.shape, dtype=np.int64)
    reconstructed = np.empty_like(weight)
    least = min(exponents)
    for first in range(0, weight.shape[1], 256):
        block = weight[:, first:first + 256]
        exponent = int(math.ceil(math.log2(float(np.max(np.abs(block))) / 127)))
        assert exponent == exponents[first // 256]
        rounded = np.round(block / 2.0**exponent)
        local = rounded.astype(np.int64)
        assert np.max(np.abs(local)) <= 127
        codes[:, first:first + 256] = local * (1 << (exponent - least))
        reconstructed[:, first:first + 256] = rounded * 2.0**exponent
    return reconstructed, codes


def exact_replay(codes, witness, saved_products):
    vector = [int(x) for x in witness["vector_codes"]]
    coordinate = witness["coordinate"]
    assert len(vector) == codes.shape[1] and max(abs(x) for x in vector) <= 2**30
    products = [sum(int(a) * b for a, b in zip(row, vector, strict=True)) for row in codes]
    assert products == [int(x) for x in saved_products]
    column = sum(int(x)**2 for x in codes[:, coordinate])
    energy = sum(x*x for x in products)
    assert column == int(witness["column_integer_energy"])
    assert energy == int(witness["product_integer_energy"])
    we, ve = witness["weight_exponent"], witness["vector_exponent"]
    raw = column * dyad(2 * we) * (2 * vector[coordinate] * dyad(ve) - energy * dyad(2 * (we + ve)))
    lower = max(Fraction(1), raw)
    assert raw == rational(witness["raw_h"]) and lower == rational(witness["lower_h"])
    excluded = [t for t in TARGETS if 4*t*t*lower > (t*t + 1)**2]
    assert excluded == witness["exactly_excluded_condition_targets"]
    bound = max(abs(int(x)) for x in codes.ravel()) * sum(abs(x) for x in vector)
    assert bound == int(witness["absolute_dot_bound"]) and bound < 2**63
    assert math.isclose(witness["condition_lower_display"], math.sqrt(float(lower)) + math.sqrt(float(lower - 1)), rel_tol=1e-12)
    return codes.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    selection_path = Path(__file__).with_name("full_operator_cases.json")
    selection = json.loads(selection_path.read_text())
    report_path = args.directory / "report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete" and len(report["cases"]) == 6
    assert report["selected_indices"] == [0, 2, 3, 4, 5, 6]
    assert report["selection_sha256"] == sha256(selection_path.read_bytes()).hexdigest()
    prior_directory = root / "reports/statistics/2026-12-11-full-operator-geometry"
    prior_bytes = (prior_directory / "evidence.zip").read_bytes()
    assert sha256(prior_bytes).hexdigest() == report["prior_capsule_sha256"]
    with zipfile.ZipFile(prior_directory / "evidence.zip") as archive:
        old_raw = archive.read("report.json")
    assert sha256(old_raw).hexdigest() == report["prior_report_sha256"]
    old = json.loads(old_raw)
    spectra = terms = 0
    maximum_spectrum_difference = 0.0
    for result, receipt in zip(report["cases"], report["inputs"]["cases"], strict=True):
        index = result["index"]
        case = selection["cases"][index]
        assert receipt["index"] == index
        assert receipt["tensors"]["weight"]["sha256"] == old["inputs"]["cases"][index]["tensors"]["weight"]["sha256"]
        weight, integers = reconstruct(weight_from_bytes(args.transient_cache, case, receipt), result["weight_pot_exponents"])
        assert sha256(weight.astype("<f8").tobytes()).hexdigest() == result["reconstructed_weight_sha256"]
        assert result["weight_pot_exponents"] == old["cases"][index]["variants"]["pot_w8"]["weight_pot_exponents"]
        path = args.directory / result["statistics"]
        assert sha256(path.read_bytes()).hexdigest() == result["statistics_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            gram = weight.T @ weight
            for kind in ("plain", "group256", "coordinate"):
                diagonal = np.sum(weight**2, axis=0)
                count = len(diagonal)
                if kind == "plain":
                    diagonal = np.ones(weight.shape[1]); count = 0
                elif kind == "group256":
                    count = (len(diagonal) + 255) // 256
                    diagonal = np.concatenate([np.repeat(np.mean(diagonal[i:i+256]), len(diagonal[i:i+256])) for i in range(0, len(diagonal), 256)])
                assert np.array_equal(diagonal, arrays[kind + "_diagonal"])
                scaled = weight / np.sqrt(diagonal)[None, :]
                eigenvalues = np.linalg.eigvalsh(scaled.T @ scaled)
                error = float(np.max(np.abs(eigenvalues - arrays[kind + "_spectrum"])))
                maximum_spectrum_difference = max(maximum_spectrum_difference, error / float(eigenvalues[-1]))
                assert error < 1e-9 * float(eigenvalues[-1]) + 1e-12
                metrics = result[kind]
                condition = math.sqrt(float(eigenvalues[-1] / eigenvalues[0]))
                assert math.isclose(condition, metrics["condition"], rel_tol=1e-4)
                assert metrics["coefficient_count"] == count and metrics["research_coefficient_bytes"] == 8 * count
                work = 0 if kind == "plain" else 3 * count if kind == "group256" else 2 * len(diagonal)
                assert metrics["additional_weighted_products_per_source_pair"] == work
                for eps in (0.01, 0.02, 0.05):
                    assert math.isclose(metrics["weighted_source_relative_limits"][str(eps)], eps / condition, rel_tol=1e-4)
                spectra += 1
            assert result["exact_certificate"]["weight_exponent"] == min(result["weight_pot_exponents"])
            terms += exact_replay(integers, result["exact_certificate"], arrays["witness_products"])
            inverse = np.linalg.solve(gram, np.eye(len(gram)))
            invariant = np.diag(gram) * np.diag(inverse)
            assert np.allclose(invariant, arrays["inverse_h_diagnostic"], rtol=1e-7, atol=1e-8)
    audit = dict(status="passed", cases=6, numerical_spectra_replayed=spectra,
                 exact_integer_product_terms_replayed=terms, exact_witnesses_replayed=6,
                 maximum_relative_spectrum_difference=maximum_spectrum_difference,
                 report_sha256=sha256(report_path.read_bytes()).hexdigest(),
                 source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Exact necessary targets for real dyadic linear W8; spectra/inverse diagnostics not certificates")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
