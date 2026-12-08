"""Source-only three-plus-one scale grids for an F2 inverse axis.

Isolate one coordinate and share a containing scale across the other three.
Current ranges alone select the isolated index; reconstruction error is never
a decision input. This is a grid reference, not an executed inverse or energy
result. Matching shared prepared-weight scales remain a separate requirement.
"""

import numpy as np

from inverse_axis_scale_sharing import group_view, ungroup_view, shared
from winograd_precision_control import Encoding


def isolate(values, *, axis, index=None, ratio=None):
    """Use a fixed index or the first maximum-range coordinate on ties.

    With a ratio, admit full sharing first, then three-plus-one sharing if the
    remaining nonzero coordinates pass the same ratio; otherwise keep their
    independent scales. Zero coordinates do not determine the live minimum.
    Reference materialization evaluates several grids; a physical encoder must
    retain the source until selection and encode only the selected grid.
    """
    if index is not None and (type(index) is not int or index not in range(4)):
        raise ValueError("a fixed coordinate in0..3 or current maximum required")
    if ratio is not None and (not np.isfinite(ratio) or ratio < 1):
        raise ValueError("finite global ratio>=1 or unconditional sharing required")
    base = shared(values, "coordinate")
    steps = group_view(base.steps, axis)
    active = group_view(np.any(values != 0, axis=-1), axis)
    live_steps = np.where(active, steps, np.float32(0))
    outlier = (
        live_steps.argmax(-1)
        if index is None
        else np.full(steps.shape[:2], index, np.int64)
    )
    isolated = np.arange(4) == outlier[..., None]
    rest = active & ~isolated
    rest_scale = np.where(rest, steps, np.float32(0)).max(-1)
    rest_scale = np.where(rest_scale > 0, rest_scale, np.float32(1))
    selected = np.where(isolated, steps, rest_scale[..., None])
    # 0 independent, 1 all-four shared, 2 isolated-plus-three shared.
    mode = np.full(outlier.shape, 2, np.uint8)
    if ratio is not None:
        common = live_steps.max(-1)
        least = np.where(active, steps, np.float32(np.inf)).min(-1)
        rest_min = np.where(rest, steps, np.float32(np.inf)).min(-1)
        full = (active.sum(-1) >= 3) & (
            common.astype(np.float64) <= ratio * least.astype(np.float64)
        )
        split = (rest.sum(-1) >= 2) & (
            rest_scale.astype(np.float64) <= ratio * rest_min.astype(np.float64)
        )
        mode = np.where(full, 1, np.where(split, 2, 0)).astype(np.uint8)
        selected = np.where(
            full[..., None],
            common[..., None],
            np.where(split[..., None], selected, steps),
        )
    selected = np.ascontiguousarray(ungroup_view(selected, axis))
    codes = np.rint(values / selected[..., None]).astype(np.int32)
    assert np.abs(codes).max(initial=0) <= 127
    return Encoding(codes, selected), dict(
        outlier=outlier,
        mode=mode,
        active=active,
        # Header selection complexity is not quantified by this reference.
        current_coordinate_ranges=int(steps.size),
    )
