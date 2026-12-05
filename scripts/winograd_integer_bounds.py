"""Conservative stage bounds for the fixed, offset-free integer F2 graph.

Symbolic coefficients retain shared source/kernel variables through the inverse.
This establishes arithmetic headroom, not a new convolution algorithm or an
implemented extension of the existing INT8-only executor.
"""

import itertools

import numpy as np

from spatial_affine_winograd import A, B, H


INT32_MAX = 2**31 - 1


def inverse_prefix_bounds():
    """Cover every subset sum in each three-term inverse dot.

    A coefficient matrix indexes the 16 source pixels and nine kernel taps.
    Coefficients are combined before taking absolute values. All channel
    contributions are still bounded conservatively by the triangle inequality.
    """
    planes = np.array(
        [
            [np.outer(np.kron(B[i], B[j]), np.kron(H[i], H[j])) for j in range(4)]
            for i in range(4)
        ],
        dtype=np.int64,
    )
    vertical = np.einsum("yi,ijab->yjab", A, planes, dtype=np.int64)
    maxima = {}
    for label, tensors in (
        ("vertical", planes),
        ("horizontal", vertical.transpose(1, 0, 2, 3)),
    ):
        maximum = 0
        witness = None
        for output in range(2):
            live = [int(i) for i in np.flatnonzero(A[output])]
            for other in range(tensors.shape[1]):
                for mask in itertools.product((False, True), repeat=len(live)):
                    selected = [i for i, present in zip(live, mask) if present]
                    coefficient = np.zeros((16, 9), np.int64)
                    for i in selected:
                        coefficient += int(A[output, i]) * tensors[i, other]
                    norm = int(np.abs(coefficient).sum())
                    if norm > maximum:
                        maximum = norm
                        witness = dict(output=output, other=other, selected=selected)
        maxima[label] = dict(coefficient_l1=maximum, witness=witness)
    return maxima


def stage_bounds(source_limit, weight_limit, channels):
    """Bounds for exact low+128*high reconstruction, then the integer inverse.

    No offsets/recentering, cross-group accumulation or FP32 scaling is covered.
    Endpoint factors are restored only after the complete digit reconstruction.
    Existing executor/codec input guards must not be relaxed from this result
    alone: they specify narrower implementations.
    """
    if (
        any(type(n) is not int or n < 1 for n in (source_limit, weight_limit, channels))
        or channels > 256
    ):
        raise ValueError("positive integer limits and one K<=256 group required")
    source_transform = 4 * source_limit
    weight_transform = 9 * weight_limit
    high = lambda n: (n + 64) // 128 if n > 127 else 0
    ah, wh = high(source_transform), high(weight_transform)
    al, wl = min(127, source_transform), min(127, weight_transform)
    digit_terms = channels * (al * wl + 128 * (al * wh + ah * wl) + 128**2 * ah * wh)
    # This includes the restored endpoint factors (unfactored H basis).
    plane = 36 * channels * source_limit * weight_limit
    prefix = inverse_prefix_bounds()
    inverse = (
        max(v["coefficient_l1"] for v in prefix.values())
        * channels
        * source_limit
        * weight_limit
    )
    return dict(
        source_limit=source_limit,
        weight_limit=weight_limit,
        channels=channels,
        source_transform_limit=source_transform,
        weight_transform_limit=weight_transform,
        source_high_limit=ah,
        weight_high_limit=wh,
        four_digit_terms_absolute_sum_bound=digit_terms,
        restored_plane_bound=plane,
        inverse_subset_sum_bound=inverse,
        inverse_prefix_coefficients=prefix,
        two_symmetric_int8_digits_sufficient=max(al, wl, ah, wh) <= 127,
        signed_int32_stage_bound_sufficient=max(digit_terms, plane, inverse)
        <= INT32_MAX,
    )
