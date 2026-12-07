"""Conservative source-only INT32 certificate for compatible integer modes.

Uses established absolute-sum bounds, not a new overflow theorem. Compatible
U8 implies spatial coefficients<=508 and one-axis coefficients<=254. Positive
weighted source sums are compared with fixed quotients; no receiving GEMM or
runtime wide multiplication is required. Failure requests a wider receiver.
"""

import numpy as np

COLUMN_COUNTS = np.array([1, 3, 3, 1], np.int64)
MAXIMUM = (1 << 31) - 1
WEIGHT_LIMITS = {"direct": 508, "one-axis": 254, "winograd": 127}
DIGIT_HIGH_LIMITS = {"direct": (32, 2), "one-axis": (64, 1), "winograd": (127, 0)}


def packet_prefix_bound(mode):
    a, b = DIGIT_HIGH_LIMITS[mode]
    return 256 * (128 * 128 + 256 * (a * 128 + 128 * b) + 65536 * a * b)


def certify(source):
    if (
        source.dtype != np.int32
        or source.ndim != 4
        or source.shape[-2:] != (4, 4)
        or not 1 <= source.shape[1] <= 256
        or np.any(np.abs(source.astype(np.int64)) > 8128)
    ):
        raise ValueError("M/C/4/4 source in[-8128,8128], C1..256 required")
    x = np.abs(source.astype(np.int64))
    sums = {
        "direct": x.sum((1, 2, 3)),
        "one-axis": (x * COLUMN_COUNTS[None, None, :, None]).sum((1, 2, 3)),
        "winograd": (
            x * COLUMN_COUNTS[None, None, :, None] * COLUMN_COUNTS[None, None, None, :]
        ).sum((1, 2, 3)),
    }
    modes = {}
    for name, value in sums.items():
        threshold = MAXIMUM // WEIGHT_LIMITS[name]
        packet = packet_prefix_bound(name)
        modes[name] = dict(
            source_weighted_sum=value.tolist(),
            threshold=threshold,
            safe32=((value <= threshold) & (packet <= MAXIMUM)).tolist(),
            maximum_weight_coefficient=WEIGHT_LIMITS[name],
            universal_digit_packet_prefix_bound=packet,
        )
    return dict(
        modes=modes,
        source_values=source.size,
        windows=len(source),
        source_maximum=8128,
        channels=source.shape[1],
        counter_full_domain_bits={"direct": 25, "one-axis": 26, "winograd": 27},
        scope="Certificate for each completed K/source-scale group under the declared integer reconstruction order. FP32 group scaling/ordered sums follow afterwards. Source sums only; no runtime product/error oracle or hardware implementation.",
    )
