"""Optional exact-zero row elision as an established comparison baseline.

This reference scans operands and compacts rows in software. A hardware
implementation may reuse quantizer zero/range flags, but its costs and ports
are not inferred from this implementation. Zero products initialize positive
FP32 zero; signed-zero bit identity must be checked for a chosen backend.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil

import torch


_ACTIVITY = ContextVar("zero_product_row_activity", default=None)
FIELDS = (
    "product_invocations",
    "dense_plane_rows",
    "selected_plane_rows",
    "dense_row_n128_windows",
    "selected_row_n128_windows",
    "dense_weight_planes",
    "selected_weight_planes",
    "nonfinite_rhs_planes",
    "lhs_scalar_values_inspected",
    "rhs_scalar_values_inspected",
    "lhs_scalar_values_gathered",
    "output_scalar_values_scattered",
    "output_scalar_values_zero_initialized",
)


def execution_snapshot():
    counters = _ACTIVITY.get()
    return None if counters is None else {key: counters[key] for key in FIELDS}


@contextmanager
def elide_zero_rows():
    counters = dict.fromkeys(FIELDS, 0)
    counters["scope"] = (
        "Executed software row selection; range/finite scans, gathers and scatters are explicit, not chip energy or timing"
    )
    token = _ACTIVITY.set(counters)
    try:
        yield counters
    finally:
        _ACTIVITY.reset(token)


def product(lhs, rhs, dense):
    counters = _ACTIVITY.get()
    if counters is None:
        return dense(lhs, rhs)
    if (
        lhs.ndim != 3
        or rhs.ndim != 3
        or lhs.shape[0] != rhs.shape[0]
        or lhs.shape[2] != rhs.shape[1]
        or lhs.device != rhs.device
    ):
        raise ValueError("matching batched matrix operands required")
    planes, rows, reduction = lhs.shape
    columns = rhs.shape[2]
    if not reduction or not columns:
        return dense(lhs, rhs)
    active = lhs.ne(0).any(-1)
    bad_weights = ~torch.isfinite(rhs).all((1, 2))
    active = active | bad_weights[:, None]
    selected = int(active.sum())
    selected_planes = int(active.any(-1).sum())
    counters["product_invocations"] += 1
    counters["dense_plane_rows"] += planes * rows
    counters["selected_plane_rows"] += selected
    counters["dense_row_n128_windows"] += planes * rows * ceil(columns / 128)
    counters["selected_row_n128_windows"] += selected * ceil(columns / 128)
    counters["dense_weight_planes"] += planes
    counters["selected_weight_planes"] += selected_planes
    counters["nonfinite_rhs_planes"] += int(bad_weights.sum())
    counters["lhs_scalar_values_inspected"] += lhs.numel()
    counters["rhs_scalar_values_inspected"] += rhs.numel()
    if selected == planes * rows:
        return dense(lhs, rhs)
    output = torch.zeros(planes, rows, columns, device=lhs.device, dtype=torch.float32)
    counters["output_scalar_values_zero_initialized"] += output.numel()
    for plane in range(planes):
        indices = active[plane].nonzero().flatten()
        count = len(indices)
        if not count:
            continue
        source = lhs[plane : plane + 1]
        if count != rows:
            source = source.index_select(1, indices)
            counters["lhs_scalar_values_gathered"] += count * reduction
        values = dense(source, rhs[plane : plane + 1])[0]
        output[plane].index_copy_(0, indices, values)
        counters["output_scalar_values_scattered"] += count * columns
    return output
