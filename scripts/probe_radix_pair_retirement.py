"""Bounded arithmetic checks for paired INT8 products on an IEEE FP32 interface.

Cases are directed synthetic dots and rounding boundaries, not captured neural
operators or a hardware performance/energy measurement. Integer arithmetic is
an offline oracle, never an additional deployed matrix multiplication.
"""

import argparse
import hashlib
from pathlib import Path
import resource

import numpy as np

from experiment_evidence import save_report, source_provenance
from radix_pair_retirement import RadixPairRetirement


ROOT = Path(__file__).resolve().parents[1]


def check_case(low, high):
    receiver = RadixPairRetirement(len(low))
    receiver.start(3)
    receiver.push(0, low.astype(np.float32))
    actual = receiver.push(1, high.astype(np.float32))
    expected = (low.astype(np.int64) + 256 * high.astype(np.int64)).astype(np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "radix_pair_retirement.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for k in (1, 7, 128, 256):
        for weight in (-128, -127, -1, 0, 1, 127):
            fingerprint, checked = hashlib.sha256(), 0
            for first in range(-32639, 32640, 128):
                values = np.arange(first, min(first + 128, 32640), dtype=np.int64)
                high = (values + 128) // 256
                low = values - 256 * high
                actual = check_case(low * weight * k, high * weight * k)
                expected = (values * weight * k).astype(np.float32)
                np.testing.assert_array_equal(
                    actual.view(np.uint32), expected.view(np.uint32)
                )
                fingerprint.update(actual.tobytes())
                checked += len(values)
            cases.append(
                dict(
                    k=k,
                    repeated_weight=weight,
                    checked_values=checked,
                    output_fp32_sha256=fingerprint.hexdigest(),
                )
            )
    boundary_hash, boundaries = hashlib.sha256(), 0
    for high in (-(2**22), -65536, -16384, -1, 0, 1, 16384, 65536, 2**22):
        for first in range(-8192, 8192, 128):
            low = np.arange(first, first + 128, dtype=np.int64)
            result = check_case(low, np.full(128, high, np.int64))
            boundary_hash.update(result.tobytes())
            boundaries += len(low)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            cases=cases,
            source_domain=[-32639, 32639],
            dot_lengths=[1, 7, 128, 256],
            uniform_dot_values_checked=sum(c["checked_values"] for c in cases),
            directed_boundary_values_checked=boundaries,
            directed_boundary_fp32_sha256=boundary_hash.hexdigest(),
            additional_partial_register_bytes=512,
            caller_owned_matrix_result_vector_bytes=512,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Requires exact integral part dots, IEEE nearest-even FP32 scaling/addition and scale application after merging.",
                "Canonical integer zero is intentional; arbitrary signed-zero backend encodings are not retained.",
                "Strict low/high row order and consume-before-reuse; masks, exponent FIFO, source scratch and result planes are additional.",
                "Synthetic arithmetic validation, not a new codec, quality measurement, bank-rate or energy result.",
            ],
        ),
    )
    print(
        f"paired retirement: {sum(c['checked_values'] for c in cases)} uniform-dot and {boundaries} boundary values pass",
        flush=True,
    )


if __name__ == "__main__":
    main()
