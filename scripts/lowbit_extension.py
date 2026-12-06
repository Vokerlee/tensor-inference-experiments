"""Current-source POT 4/5-bit selection with a causal, chunked fine trial.

This is a numerical research reference. A full range reduction precedes the
trial; failed rows retain their original source for direct coarse encoding.
LOW4 plus a virtual sign extension is established arithmetic, not a new MAC.
Packet sizes below describe an unsynthesized layout, not actual transactions.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Encoding:
    codes: np.ndarray
    exponents: np.ndarray
    fine: np.ndarray
    counts: dict
    steps: np.ndarray | None = None


def exponents(maximum, bits):
    fraction, exponent = np.frexp(maximum / ((1 << (bits - 1)) - 1))
    exponent -= fraction == 0.5
    return np.where(maximum > 0, exponent, 0).astype(np.int16)


def extension(codes):
    """Recover signed fine5 codes from LOW4 and the sign of a flagged LOW."""
    q = np.asarray(codes)
    if q.dtype != np.int8 or np.any((q < -15) | (q > 15)):
        raise ValueError("symmetric signed5 codes required")
    high = (q.astype(np.int16) + 8) // 16
    low = (q.astype(np.int16) - 16 * high).astype(np.int8)
    mask = high != 0
    recovered = low.astype(np.int16) + 16 * np.where(mask, np.where(low < 0, 1, -1), 0)
    np.testing.assert_array_equal(recovered, q)
    return low, mask


def encode(values, *, outputs, policy, group=256, lanes=128):
    """Encode original rows directly, without fine8-to-coarse double rounding.

    uniform4/5/6/8 are containing symmetric grids. fixed8 accepts a fine5 row
    with at most eight LOW4 overflows. width16 instead uses min(K,16*K/fullN).
    Fine rows with zero overflows retain their fine exponent without a repair.
    Zero width budget bypasses the trial. Source/LOW/bitmap buffering, queues
    and ports are costs outside this numerical oracle.
    """
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or type(outputs) is not int
        or outputs < 1
        or group != 256
        or lanes not in (1, 8, 16, 32, 64, 128, 256)
        or policy
        not in ("uniform4", "uniform5", "uniform6", "uniform8", "fixed8", "width16")
    ):
        raise ValueError(
            "finite FP32 rows, full output width and a known K256 policy required"
        )
    rows, width = x.shape
    cells = np.pad(x, ((0, 0), (0, (-width) % group))).reshape(rows, -1, group)
    maximum = np.max(np.abs(cells.astype(np.float64)), axis=-1)
    active = maximum > 0
    codes = np.zeros(cells.shape, np.int8)
    steps = np.zeros(maximum.shape, np.int16)
    fine = np.zeros(maximum.shape, bool)
    counts = dict(
        source_values=x.size,
        range_values=x.size,
        source_groups=maximum.size,
        active_groups=int(active.sum()),
        fine_groups=0,
        fine_encoder_values=0,
        coarse_encoder_values=0,
        rejected_before_full_trial_groups=0,
        fine_chunks=0,
        coarse_chunks=0,
        virtual_sign_positions=0,
        virtual_sign_product_opportunities=0,
        proposed_source_layout_bytes=0,
    )
    uniform = policy.startswith("uniform")
    bits = int(policy[-1]) if uniform else 5
    fine_exp = exponents(maximum, bits)
    coarse_exp = exponents(maximum, 4) if not uniform else None
    for g in range(cells.shape[1]):
        k = min(group, width - g * group)
        enabled = active[:, g].copy()
        degree = np.zeros(rows, np.uint16)
        threshold = min(k, 8 if policy == "fixed8" else 16 * k // outputs)
        if not uniform and threshold == 0:
            enabled[:] = False
        for start in range(0, k, lanes):
            chosen = np.flatnonzero(enabled)
            if not len(chosen):
                break
            stop = min(k, start + lanes)
            q = np.rint(
                np.ldexp(
                    cells[chosen, g, start:stop].astype(np.float64),
                    -fine_exp[chosen, g, None],
                )
            ).astype(np.int8)
            codes[chosen, g, start:stop] = q
            counts["fine_encoder_values"] += q.size
            counts["fine_chunks"] += len(chosen)
            if not uniform:
                degree[chosen] += np.count_nonzero((q < -8) | (q > 7), axis=-1).astype(
                    np.uint16
                )
                rejected = chosen[degree[chosen] > threshold]
                enabled[rejected] = False
                if stop < k:
                    counts["rejected_before_full_trial_groups"] += len(rejected)
        steps[:, g] = fine_exp[:, g]
        if not uniform:
            fine[:, g] = enabled
            rejected = np.flatnonzero(active[:, g] & ~enabled)
            for start in range(0, k, lanes):
                stop = min(k, start + lanes)
                q = np.rint(
                    np.ldexp(
                        cells[rejected, g, start:stop].astype(np.float64),
                        -coarse_exp[rejected, g, None],
                    )
                ).astype(np.int8)
                codes[rejected, g, start:stop] = q
                counts["coarse_encoder_values"] += q.size
                counts["coarse_chunks"] += len(rejected)
            steps[rejected, g] = coarse_exp[rejected, g]
        elif bits == 5:
            fine[:, g] = active[:, g]
        d = np.count_nonzero((codes[:, g, :k] < -8) | (codes[:, g, :k] > 7), axis=-1)
        # Only five-bit modes use the proposed LOW4/position-or-bitmap format.
        if not uniform or bits == 5:
            counts["virtual_sign_positions"] += int(d.sum())
            counts["virtual_sign_product_opportunities"] += int(d.sum()) * outputs
            counts["proposed_source_layout_bytes"] += rows * (
                (4 * k + 7) // 8 + 3
            ) + int(np.minimum(d, (k + 7) // 8).sum())
        else:
            counts["proposed_source_layout_bytes"] += rows * ((bits * k + 7) // 8 + 2)
    counts["fine_groups"] = int(fine.sum())
    counts["total_encoder_values"] = (
        counts["fine_encoder_values"] + counts["coarse_encoder_values"]
    )
    counts["uniform_direct_source_layout_bytes"] = (
        sum(
            rows * ((bits * min(group, width - g * group) + 7) // 8 + 2)
            for g in range(cells.shape[1])
        )
        if uniform
        else None
    )
    return Encoding(codes, steps, fine, counts)
