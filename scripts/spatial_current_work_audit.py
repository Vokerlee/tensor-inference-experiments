"""Independent exact-digit work counts for the *current* operand codes.

No producer execution, cost selector or quantizer is imported. This separates
new linear-quantized cases from historical POT masks and does not model cycles.
"""

import numpy as np

from audit_spatial_affine_winograd import INPUT
from spatial_digit_audit import centered, digits


def current_work(source, weights, mode):
    tiles = (
        np.stack(
            [
                source[:, :, y : y + 4, x : x + 4]
                for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
            ],
            1,
        )
        .reshape(-1, source.shape[1], 4, 4)
        .astype(np.int64)
    )
    rows, channels = tiles.shape[:2]
    outputs = len(weights)
    raw_left = (
        (INPUT @ tiles @ INPUT.T).transpose(2, 3, 0, 1).reshape(16, rows, channels)
    )
    left, offset = centered(raw_left, 2, mode)
    lhs = digits(left)
    source_live = np.stack([np.any(part, axis=2) for part in lhs], -1)
    kernel = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 1]], np.int64)
    transformed = (
        (kernel @ weights.astype(np.int64) @ kernel.T)
        .transpose(2, 3, 1, 0)
        .reshape(16, channels, outputs)
    )
    rhs = digits(transformed)
    direct = np.zeros(rows, np.int64)
    for y in range(2):
        for x in range(2):
            taps = (
                tiles[:, :, y : y + 3, x : x + 3]
                .transpose(0, 2, 3, 1)
                .reshape(rows, -1)
            )
            for first in range(0, taps.shape[-1], 256):
                direct += np.any(taps[:, first : first + 256] != 0, axis=1)
    pair_vectors = np.zeros((2, 2), np.int64)
    fast = fallback = fallback_vectors = corrections = banks = 0
    for first in range(0, outputs, 128):
        last = min(outputs, first + 128)
        weight_live = np.stack(
            [np.any(part[:, :, first:last], axis=(1, 2)) for part in rhs], -1
        )
        candidate = (source_live.sum(-1) * weight_live.sum(-1)[:, None]).sum(0)
        selected = candidate < direct
        fast += int(selected.sum())
        fallback += int((~selected).sum())
        fallback_vectors += int(direct[~selected].sum())
        corrections += int(np.count_nonzero(offset[:, selected]))
        banks += int(weight_live.sum()) * 256 * 128
        for a in range(2):
            for b in range(2):
                pair_vectors[a, b] += int(
                    (source_live[:, selected, a] & weight_live[:, b, None]).sum()
                )
    baseline = int(direct.sum() * ((outputs + 127) // 128))
    issued = int(pair_vectors.sum()) + fallback_vectors
    return dict(
        direct_vectors=baseline,
        issued_vectors=issued,
        saved_vectors=baseline - issued,
        fast_rows=fast,
        fallback_rows=fallback,
        fallback_vectors=fallback_vectors,
        digit_pair_vectors=pair_vectors.tolist(),
        source_offset_vector_multiplications=corrections,
        source_offset_physical_scalar_lanes=corrections * 128,
        fast_inverse_physical_scalar_additions=fast * 24 * 128,
        prepared_weight_digit_bank_bytes=banks,
        direct_weight_live_code_bytes=weights.size,
    )
