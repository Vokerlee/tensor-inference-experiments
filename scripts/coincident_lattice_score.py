"""Exact score-lane gating when two reconstructed integer candidates coincide.

This is standard operand gating applied to the existing selector, not a new
quantization rule. Both candidate encoders and an equality test remain. A
fraction of inactive scalar score lanes is not a hardware energy saving.
"""

import numpy as np


def gated_decision(reference, first, second, *, certified):
    """Return the unchanged decision and score plus scalar activity statistics.

    Integers share the same fine binary base. Coincident candidates contribute
    exactly zero to both the squared-error difference and uncertainty margin,
    including coincident nonzero values. Last-axis rows contain at most256
    valid values; padding is not added to the observed work.
    """
    arrays = [np.asarray(value) for value in (reference, first, second)]
    if (
        any(value.dtype.kind not in "iu" for value in arrays)
        or arrays[0].ndim < 1
        or arrays[0].size == 0
        or not 1 <= arrays[0].shape[-1] <= 256
        or any(value.shape != arrays[0].shape for value in arrays)
        or any(np.any((value < -120) | (value > 120)) for value in arrays)
    ):
        raise ValueError("matching bounded integer rows of width1..256 required")
    r, a, b = [value.astype(np.int64) for value in arrays]
    active = a != b
    delta_terms = np.zeros(a.shape, np.int64)
    margin_terms = np.zeros(a.shape, np.int64)
    ar, br = r[active] - a[active], r[active] - b[active]
    delta_terms[active] = ar * ar - br * br
    margin_terms[active] = np.abs(a[active] - b[active])
    delta, margin = delta_terms.sum(axis=-1), margin_terms.sum(axis=-1)
    flat = active.reshape(-1, active.shape[-1])
    zero = ((a == 0) & (b == 0)).reshape(flat.shape)
    row_histogram = np.bincount(flat.sum(axis=-1), minlength=257)
    packet_counts = {}
    for lanes in (32, 128):
        packets, active_packets = 0, 0
        for start in range(0, flat.shape[-1], lanes):
            chunk = flat[:, start : start + lanes]
            packets += len(chunk)
            active_packets += int(chunk.any(axis=-1).sum())
        packet_counts[str(lanes)] = dict(
            packets=packets,
            active_packets=active_packets,
            zero_only_packets=sum(
                int(zero[:, start : start + lanes].all(axis=-1).sum())
                for start in range(0, flat.shape[-1], lanes)
            ),
        )
    statistics = dict(
        valid_values=a.size,
        equality_comparisons=a.size,
        active_score_values=int(active.sum()),
        coincident_zero_values=int(((~active) & (a == 0)).sum()),
        coincident_nonzero_values=int(((~active) & (a != 0)).sum()),
        divergent_zero_delta_values=int((active & (delta_terms == 0)).sum()),
        groups=flat.shape[0],
        divergent_values_per_group_histogram=row_histogram.tolist(),
        score_packets=packet_counts,
    )
    return delta + (margin if certified else 0) < 0, delta, margin, statistics
