"""Reproduce the constructed quantized-reference prefix pilot without models."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiment_evidence import source_provenance
from quantized_reference_prefix import quantize, reference, reference_error_bound, verify

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, ["array_evidence_audit.py", "experiment_evidence.py",
        "quantized_reference_prefix.py", "probe_quantized_reference_prefix.py"])
    rng = np.random.default_rng(2026120912)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for case, (m, k, n) in enumerate(((32, 128, 128), (128, 128, 128), (512, 128, 128))):
        a = np.ldexp(rng.integers(-127, 128, (m, k)).astype(np.float32), rng.integers(-4, 5, (m, k)))
        b = np.ldexp(rng.integers(-127, 128, (k, n)).astype(np.float32), rng.integers(-4, 5, (k, n)))
        candidate_start = perf_counter()
        candidate = a @ b
        candidate_seconds = perf_counter() - candidate_start
        np.savez_compressed(output / f"case{case}-inputs.npz", a=a, b=b, candidate=candidate)
        # Reference output is diagnostic only and never supplied to verify().
        reference_start = perf_counter()
        target = reference(a, b)
        reference_seconds = perf_counter() - reference_start
        exact = a.astype(np.float64) @ b.astype(np.float64)
        beta = reference_error_bound(a, b)
        assert np.all(np.abs(target - exact) <= beta)
        assert np.all(np.abs(candidate - exact) <= beta)
        for bits in (4, 8):
            expected_q, expected_e = quantize(target, bits)
            fast_q, fast_e = quantize(candidate, bits)
            for method in ("source-bound", "sketch"):
                arrays, statistics = verify(a, b, candidate, bits, method=method, seed=2026120913 + case)
                assert np.array_equal(arrays["codes"], expected_q), statistics
                assert np.array_equal(arrays["exponents"], expected_e), statistics
                filename = f"case{case}-a{bits}-{method}.npz"
                np.savez_compressed(output / filename, **arrays)
                statistics.update(case=case, candidate_seconds=candidate_seconds,
                    uniform_reference_seconds=reference_seconds,
                    total_with_candidate_seconds=statistics["seconds"] + candidate_seconds,
                    source_code_mismatches=int((fast_q != expected_q).sum()),
                    source_scale_mismatches=int((fast_e != expected_e).sum()), arrays=filename)
                records.append(statistics)
                print(json.dumps(statistics), flush=True)
    report = dict(status="complete", **provenance, records=records,
                  limits=["Constructed BF16-exact dyadic inputs, not neural-network activation frequency.",
                          "Reference is declared sequential FP32 multiply/add, not arbitrary/custom accelerator arithmetic.",
                          "Exact signed integer projections require the checked bounded-grid contract.",
                          "Fresh independent uniform sign model gives a simultaneous probabilistic guarantee; finite tests do not prove it.",
                          "Python/NumPy CPU simulator timings only; no target-device timing/energy claim."])
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
