"""Current source-scale sharing along an F2 inverse axis.

Uses established containing FP32/INT8 quantization. No weights/products/output
errors inform the range-only selector. Integer inverse eligibility additionally
requires prepared weights to share the same axis scale; this is not proved here.
"""

import numpy as np

from winograd_precision_control import Encoding, encode

MODES = ("coordinate", "column", "row", "tile")


def group_view(values, axis):
    if (
        axis not in ("column", "row")
        or values.ndim not in (2, 3)
        or values.shape[0] != 16
    ):
        raise ValueError("16 coordinate planes and a row/column axis required")
    shaped = values.reshape(4, 4, *values.shape[1:])
    order = (1, 2, 0) if axis == "column" else (0, 2, 1)
    return shaped.transpose((*order, 3) if values.ndim == 3 else order)


def ungroup_view(values, axis):
    if (
        axis not in ("column", "row")
        or values.ndim not in (3, 4)
        or values.shape[0] != 4
        or values.shape[2] != 4
    ):
        raise ValueError("four groups of four coordinate rows required")
    order = (2, 0, 1) if axis == "column" else (0, 2, 1)
    ordered = values.transpose((*order, 3) if values.ndim == 4 else order)
    shape = (
        (16, values.shape[1], values.shape[-1])
        if values.ndim == 4
        else (16, values.shape[1])
    )
    return ordered.reshape(shape)


def shared(values, mode):
    if (
        mode not in MODES
        or values.dtype != np.float32
        or values.ndim != 3
        or values.shape[0] != 16
        or not 1 <= values.shape[2] <= 256
    ):
        raise ValueError("FP32 F2 16/M/K<=256 source and declared grouping required")
    if mode == "coordinate":
        return encode(values, 8)
    m, c = values.shape[1:]
    if mode == "tile":
        grouped = values.reshape(4, 4, m, c).transpose(2, 0, 1, 3).reshape(m, 16 * c)
        result = encode(grouped, 8)
        codes = result.codes.reshape(m, 4, 4, c).transpose(1, 2, 0, 3).reshape(16, m, c)
        steps = np.broadcast_to(result.steps, (16, m)).copy()
    else:
        grouped = group_view(values, mode)
        result = encode(grouped.reshape(4, m, 4 * c), 8)
        codes = ungroup_view(result.codes.reshape(4, m, 4, c), mode)
        steps = ungroup_view(
            np.broadcast_to(result.steps[:, :, None], (4, m, 4)), mode
        ).copy()
    return Encoding(np.ascontiguousarray(codes), np.ascontiguousarray(steps))


def select(values, baseline, candidate, *, axis, ratio):
    """Admit range sharing only when conservative source-active scale work falls.

    Candidate reconstructions/SSE are NOT selector inputs. Active flags come
    from original values; quantization-created zero vectors are not credited.
    Candidate codes are materialized only for this reference comparison. A
    deployed encoder would retain current4K values, decide from headers, and
    encode the chosen grid once. No hardware throughput is claimed.
    """
    if ratio is not None and (not np.isfinite(ratio) or ratio < 1):
        raise ValueError("range ratio>=1 or explicit unbounded None required")
    active = group_view(np.any(values != 0, axis=-1), axis)
    steps = group_view(baseline.steps, axis)
    proposed = group_view(candidate.steps, axis)
    assert np.all(proposed == proposed[:, :, :1])
    minimum = np.where(active, steps, np.float32(np.inf)).min(-1)
    early = active.sum(-1)
    late = active[:, :, :3].any(-1).astype(np.int32) + active[:, :, 1:].any(-1)
    admitted = late < early
    if ratio is not None:
        admitted &= proposed[:, :, 0].astype(np.float64) <= ratio * minimum.astype(
            np.float64
        )
    plane_flags = ungroup_view(
        np.broadcast_to(admitted[:, :, None], active.shape), axis
    )
    result = Encoding(
        np.where(plane_flags[:, :, None], candidate.codes, baseline.codes),
        np.where(plane_flags, candidate.steps, baseline.steps),
    )
    return result, dict(
        admitted=admitted,
        eligible_groups=admitted.size,
        shared_groups=int(admitted.sum()),
        source_active_early_scale_vectors=int(early.sum()),
        potential_scale_vectors=int(np.where(admitted, late, early).sum()),
        range_compares=admitted.size,
        scope="Conditional per-N-panel scale vectors under a shared prepared-weight axis. Source-only flags and current scales, no output accuracy/weight oracle. Scalar work, retention and tags remain additional costs.",
    )


def orient(encoding, axis):
    if axis == "column":
        return encoding

    def transpose(value):
        return np.ascontiguousarray(
            value.reshape(4, 4, *value.shape[1:]).swapaxes(0, 1).reshape(value.shape)
        )

    return Encoding(transpose(encoding.codes), transpose(encoding.steps))
