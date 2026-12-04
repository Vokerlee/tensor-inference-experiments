"""Count shared-zero opportunities without treating scalar zeros as skipped work.

This is a hypothetical gather-capable K256/N128 schedule ledger. It is not a
cycle or energy model. Cross-group packing is admitted only when every row in
a cohort has the same total scale exponent across all original K groups.
"""

import numpy as np


def quantize(values, bits, reduction=256):
    """Live symmetric RNE with the smallest containing binary step per row/group."""
    values = np.asarray(values, dtype=np.float64)
    if (
        values.ndim != 2
        or min(values.shape) < 1
        or values.shape[1] % reduction
        or type(bits) is not int
        or not 2 <= bits <= 8
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "finite complete row/group input and integer bits in2..8 required"
        )
    grouped = values.reshape(len(values), -1, reduction)
    maximum = np.max(np.abs(grouped), axis=-1)
    limit = 2 ** (bits - 1) - 1
    fraction, exponent = np.frexp(maximum / limit)
    exponent -= fraction == 0.5
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int16)
    codes = np.rint(np.ldexp(grouped, -exponent[..., None])).astype(np.int8)
    if np.max(np.abs(codes.astype(np.int16))) > limit:
        raise ValueError("quantization containment failed")
    return codes.reshape(values.shape), exponent


def census(codes, total_exponents, cohort, reduction=256):
    """Enumerate contiguous row cohorts, retaining the final short cohort.

    Counts named row_blocks include actual rows, not padded M slots. Weight
    configurations count a K256/N128 block separately for each cohort; no
    cross-cohort weight retention is assumed. The optimistic ledger ignores
    scale boundaries and must never be reported as a realizable schedule.
    """
    codes = np.asarray(codes)
    exponents = np.asarray(total_exponents)
    if (
        codes.ndim != 2
        or min(codes.shape) < 1
        or cohort < 1
        or reduction < 1
        or codes.shape[1] % reduction
        or not np.issubdtype(codes.dtype, np.integer)
        or not np.issubdtype(exponents.dtype, np.integer)
        or exponents.shape != (len(codes), codes.shape[1] // reduction)
    ):
        raise ValueError(
            "integer codes, row/group exponents and positive sizes required"
        )
    records = []
    for start in range(0, len(codes), cohort):
        part = codes[start : start + cohort]
        scale = exponents[start : start + cohort]
        active = np.any(part != 0, axis=0).reshape(-1, reduction).sum(axis=1)
        compatible = bool(np.all(scale == scale[:, :1]))
        group_blocks = int(np.count_nonzero(active))
        optimistic = (int(active.sum()) + reduction - 1) // reduction
        legal = optimistic if compatible else group_blocks
        records.append(
            dict(
                start=start,
                rows=len(part),
                active_k_by_group=active.tolist(),
                common_zero_slots=int(len(part) * (part.shape[1] - active.sum())),
                cross_group_scale_compatible=compatible,
                baseline_blocks=len(active),
                within_group_blocks=group_blocks,
                scale_compatible_blocks=legal,
                optimistic_blocks=optimistic,
            )
        )
    totals = {}
    for mode in ("baseline", "within_group", "scale_compatible", "optimistic"):
        totals[mode + "_weight_configurations"] = sum(
            row[mode + "_blocks"] for row in records
        )
        totals[mode + "_row_blocks"] = sum(
            row["rows"] * row[mode + "_blocks"] for row in records
        )
    return dict(
        cohort_rows=cohort,
        shape=list(codes.shape),
        scalar_zero_fraction=float(np.mean(codes == 0)),
        common_zero_fraction=sum(row["common_zero_slots"] for row in records)
        / codes.size,
        scale_compatible_rows=sum(
            row["rows"] for row in records if row["cross_group_scale_compatible"]
        ),
        buffered_code_bytes=min(cohort, len(codes)) * codes.shape[1],
        mask_bytes=(codes.shape[1] + 7) // 8,
        totals=totals,
        cohorts=records,
    )
