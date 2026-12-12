"""Specified unfused FP32 reductions and paid source-only error bounds.

This is a numerical software model. Its scalar counts are not accelerator
timing or energy. Bound premises exclude inexact/subnormal nonzero products
and overflowing intermediates; they do not specify arbitrary BLAS arithmetic.
"""

from fractions import Fraction

import numpy as np


K_PANEL = 128
N_PANEL = 128


def finite_bf16(values):
    if (values.dtype != np.float32 or not np.isfinite(values).all()
            or np.any(values.view(np.uint32) & 0xFFFF)):
        raise ValueError("finite BF16 values stored in FP32 required")


def upper32(values):
    """Upward conversion of nonnegative binary64 values, allowing +infinity."""
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).any() or (values < 0).any():
        raise ValueError("nonnegative upper-bound operands required")
    with np.errstate(over="ignore"):
        rounded = values.astype(np.float32)
    return np.where(rounded.astype(np.float64) < values,
                    np.nextafter(rounded, np.float32(np.inf)), rounded)


def upper_product(left, right):
    # A product of two finite FP32 significands is exact in binary64.
    # Do not silently define 0*infinity in a source bound.
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if (not np.isfinite(left).all() or not np.isfinite(right).all()
            or (left < 0).any() or (right < 0).any()):
        raise ValueError("finite nonnegative upper-product operands required")
    return upper32(left.astype(np.float64) * right.astype(np.float64))


def upper_add(left, right):
    left, right = np.broadcast_arrays(np.asarray(left, dtype=np.float32),
                                      np.asarray(right, dtype=np.float32))
    if (np.isnan(left).any() or np.isnan(right).any()
            or (left < 0).any() or (right < 0).any()):
        raise ValueError("nonnegative addition required")
    a, b = left.astype(np.float64), right.astype(np.float64)
    total = a + b
    rounded = upper32(total)
    # A tiny positive addend can be lost even by binary64. In that case the
    # larger operand is already an exact FP32 word and requires its successor.
    lost = np.isfinite(total) & (total == np.maximum(a, b)) & (np.minimum(a, b) > 0)
    return np.where(lost, np.nextafter(rounded, np.float32(np.inf)), rounded)


def upper_sum(values, *, axis=-1):
    values = np.moveaxis(np.asarray(values, dtype=np.float32), axis, -1)
    if not values.shape[-1]:
        raise ValueError("nonempty reduction required")
    width = 1 << (values.shape[-1] - 1).bit_length()
    values = np.pad(values, [(0, 0)] * (values.ndim - 1)
                    + [(0, width - values.shape[-1])])
    while values.shape[-1] > 1:
        values = upper_add(values[..., ::2], values[..., 1::2])
    return values[..., 0]


def upper_root(values):
    values = np.asarray(values, dtype=np.float32)
    if (values < 0).any() or not np.isfinite(values).all():
        raise ValueError("finite nonnegative root input required")
    rounded = np.sqrt(values.astype(np.float64)).astype(np.float32)
    # The square of the FP32 trial is exact in binary64, so this comparison
    # checks direction even if the binary64 square root itself was rounded.
    inward = rounded.astype(np.float64) ** 2 < values.astype(np.float64)
    return np.where(inward, np.nextafter(rounded, np.float32(np.inf)), rounded)


def gamma_upper(depth):
    if not isinstance(depth, int) or not 0 <= depth < 2**24:
        raise ValueError("valid fixed rounding depth required")
    exact = Fraction(depth, 2**24 - depth)
    rounded = np.float32(float(exact))
    if Fraction.from_float(float(rounded)) < exact:
        rounded = np.nextafter(rounded, np.float32(np.inf))
    return rounded


def reduction_depths(parts):
    if not isinstance(parts, int) or parts < 1:
        raise ValueError("positive number of physical K128 parts required")
    # Conservative depths count even exact zero-initial additions. Within a
    # partial: H has 128 additions, C has 32 chain plus four merge additions.
    # Both then have 'parts' ordered partial-result merge additions.
    return K_PANEL + parts, K_PANEL // 4 + 4 + parts


def matrix_pair(left, right):
    """Execute both declared graphs, rejecting a violated bound domain."""
    finite_bf16(left)
    finite_bf16(right)
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]
            or min(*left.shape, *right.shape) < 1 or right.shape[0] % K_PANEL):
        raise ValueError("matching nonempty matrices with padded K128 parts required")
    m, k, n = left.shape[0], left.shape[1], right.shape[1]
    reference = np.zeros((m, n), dtype=np.float32)
    candidate = np.zeros_like(reference)
    zero_products = 0
    for start in range(0, k, K_PANEL):
        products = np.multiply(left[:, start:start + K_PANEL, None],
                               right[None, start:start + K_PANEL, :], dtype=np.float32)
        nonzero_operands = ((left[:, start:start + K_PANEL, None] != 0)
                            & (right[None, start:start + K_PANEL, :] != 0))
        magnitudes = products.view(np.uint32) & 0x7FFFFFFF
        if (not np.isfinite(products).all()
                or np.any(nonzero_operands & (magnitudes < 0x00800000))):
            raise ValueError("product underflow/subnormal/overflow outside bound domain")
        zero_products += int((products == 0).sum())
        ordered = np.zeros_like(reference)
        for index in range(K_PANEL):
            ordered = np.add(ordered, products[:, index, :], dtype=np.float32)
            if not np.isfinite(ordered).all():
                raise ValueError("reference intermediate overflow")
        chains = np.zeros((4, m, n), dtype=np.float32)
        for index in range(K_PANEL // 4):
            chains = np.add(chains, products[:, 4 * index:4 * index + 4, :].transpose(1, 0, 2),
                            dtype=np.float32)
            if not np.isfinite(chains).all():
                raise ValueError("candidate chain overflow")
        merged = np.zeros_like(reference)
        for lane in range(4):
            merged = np.add(merged, chains[lane], dtype=np.float32)
            if not np.isfinite(merged).all():
                raise ValueError("candidate chain merge overflow")
        reference = np.add(reference, ordered, dtype=np.float32)
        candidate = np.add(candidate, merged, dtype=np.float32)
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError("partial-result merge overflow")
    parts = k // K_PANEL
    return reference, candidate, dict(
        products_each=m * k * n, product_zero_each=zero_products,
        reference_additions=m * n * (k + parts),
        candidate_additions=m * n * (k + 5 * parts),
        reference_depth=reduction_depths(parts)[0],
        candidate_depth=reduction_depths(parts)[1], fused=False,
    )


def source_bounds(left, right):
    """Prepare weight summaries and obtain weighted/Cauchy/expensive controls.

    The expensive per-output absolute-product allowance is diagnostic only.
    All matrices have already passed matrix_pair's native-domain checks.
    """
    finite_bf16(left)
    finite_bf16(right)
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]
            or min(*left.shape, *right.shape) < 1
            or right.shape[0] % K_PANEL or right.shape[1] % N_PANEL):
        raise ValueError("padded K128 and complete N128 panels required")
    m, k, n = left.shape[0], left.shape[1], right.shape[1]
    magnitude_left, magnitude_right = np.abs(left), np.abs(right)
    beta = magnitude_right.reshape(k, n // N_PANEL, N_PANEL).max(axis=-1).T
    left_norm = upper_root(upper_sum(upper_product(magnitude_left, magnitude_left)))
    right_norm = upper_root(upper_sum(upper_product(magnitude_right, magnitude_right), axis=0))
    depths = reduction_depths(k // K_PANEL)
    coefficient = upper_add(gamma_upper(depths[0]), gamma_upper(depths[1]))
    if not np.isfinite(left_norm).all() or not np.isfinite(right_norm).all():
        raise ValueError("norm preparation overflow requires a different bound domain")
    weighted = np.empty((m, n), dtype=np.float32)
    diagnostic = np.empty_like(weighted)
    for panel in range(n // N_PANEL):
        selected = slice(panel * N_PANEL, (panel + 1) * N_PANEL)
        row_sum = upper_sum(upper_product(magnitude_left, beta[panel]))
        if not np.isfinite(row_sum).all():
            raise ValueError("weighted live sum overflow requires a different bound domain")
        weighted[:, selected] = upper_product(coefficient, row_sum[:, None])
        products = upper_product(magnitude_left[:, :, None], magnitude_right[None, :, selected])
        dot_sum = upper_sum(products, axis=1)
        if not np.isfinite(dot_sum).all():
            raise ValueError("diagnostic absolute-product sum overflow")
        diagnostic[:, selected] = upper_product(coefficient, dot_sum)
    cauchy_products = upper_product(left_norm[:, None], right_norm[None, :])
    if not np.isfinite(cauchy_products).all():
        raise ValueError("Cauchy product overflow requires a different bound domain")
    cauchy = upper_product(coefficient, cauchy_products)
    if not all(np.isfinite(item).all() for item in (weighted, cauchy, diagnostic)):
        raise ValueError("final error allowance overflow")
    return dict(weighted=weighted, cauchy=cauchy, combined=np.minimum(weighted, cauchy),
                diagnostic=diagnostic, beta=beta, left_norm=left_norm, right_norm=right_norm,
                coefficient=np.array(coefficient, dtype=np.float32))
