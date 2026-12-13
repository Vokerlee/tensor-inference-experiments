"""Finite matrix graphs and paid directed source enclosures for one fixed test.

Classical interval/roundoff arithmetic, not a new numerical theorem. Native
operations use unfused FP32 RNE with gradual underflow. Output INT encodings
do not change these BF16 matrix operands or the target's FP32 output service.
"""

from dataclasses import dataclass

import numpy as np

from bf16_observation_contract import outward32
from native_join_arithmetic import finite_bf16, gamma_upper, upper_add, upper_product, upper_sum, upper32


@dataclass(frozen=True)
class Recipe:
    identifier: int
    name: str
    first_weight: float
    other_weight: float
    bias: float


RECIPES = (
    Recipe(0, "initial", 1, 1, 0),
    Recipe(1, "settle", 193 / 32768, 193 / 32768, 0),
    Recipe(2, "warm", 1 / 128, 1 / 128, 1 / 128),
    Recipe(3, "probe", 53 / 4096, 3 / 256, 0),
    Recipe(4, "average", 1 / 128, 1 / 128, 0),
    Recipe(5, "shrink", 1 / 4096, 1 / 4096, 1.5),
)
PROGRAM = (0, 1, 2, 2, 3, 4, 5)
SIGMA = np.float32(2**-149)
SAFE_LIMIT = np.float32(2**127)


def weights(recipe):
    result = np.full((128, 128), recipe.other_weight, dtype=np.float32)
    result[:, 0] = recipe.first_weight
    finite_bf16(result)
    return result


def prepare(matrix, bias):
    finite_bf16(matrix)
    if matrix.shape != (128, 128) or not np.isfinite(bias):
        raise ValueError("finite K128 N128 weights and bias required")
    return dict(positive=np.maximum(matrix, 0).max(axis=1),
                negative=np.maximum(-matrix, 0).max(axis=1),
                absolute=np.abs(matrix).max(axis=1), bias=np.float32(abs(bias)))


def _products(source, matrix):
    finite_bf16(source)
    finite_bf16(matrix)
    if source.shape != (1, 128) or matrix.shape != (128, 128):
        raise ValueError("frozen M1 K128 N128 operands required")
    with np.errstate(over="ignore", under="ignore"):
        products = np.multiply(source[:, :, None], matrix[None, :, :], dtype=np.float32)
    if not np.isfinite(products).all():
        raise ValueError("native product overflow")
    return products


def _finish(result, bias):
    if bias:
        with np.errstate(over="ignore"):
            result = np.add(result, np.float32(bias), dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("native intermediate or bias overflow")
    return result


def ordered(source, matrix, bias=0):
    """Actually execute H; no diagnostic result is accepted as an argument."""
    products = _products(source, matrix)
    result = np.zeros((1, 128), dtype=np.float32)
    for k in range(128):
        with np.errstate(over="ignore"):
            result = np.add(result, products[:, k, :], dtype=np.float32)
        _finish(result, 0)
    return _finish(np.add(np.zeros_like(result), result, dtype=np.float32), bias)


def candidate(source, matrix, bias=0):
    """Execute only C, including underflow rather than rejecting tiny products."""
    products = _products(source, matrix)
    chains = np.zeros((4, 1, 128), dtype=np.float32)
    for k in range(32):
        with np.errstate(over="ignore"):
            chains = np.add(chains, products[:, 4 * k:4 * k + 4, :].transpose(1, 0, 2), dtype=np.float32)
        _finish(chains, 0)
    result = np.zeros((1, 128), dtype=np.float32)
    for chain in chains:
        with np.errstate(over="ignore"):
            result = np.add(result, chain, dtype=np.float32)
        _finish(result, 0)
    return _finish(np.add(np.zeros_like(result), result, dtype=np.float32), bias)


def endpoint_add(base, delta, *, upper):
    """Outward after EACH binary operation, including binary64's own rounding."""
    total = np.asarray(base, dtype=np.float64) + np.asarray(delta, dtype=np.float64)
    return outward32(np.nextafter(total, np.inf if upper else -np.inf), upper=upper)


def positive_difference(larger, smaller):
    total = larger.astype(np.float64) - smaller.astype(np.float64)
    return np.where(larger == smaller, np.float32(0),
                    upper32(np.nextafter(total, np.inf)))


def source_enclosure(source, low, high, descriptor, *, biased=False, contract="unfused-rne-gradual"):
    """Admit ALL possible H intermediates before executing any reference graph.

    The stored descriptor is trusted only after weight-version preparation;
    this function cannot detect a substituted matrix from a pointer/checksum.
    Its live source sums are O(K) per N128 panel, not another receiving GEMM.
    """
    if contract != "unfused-rne-gradual":
        raise ValueError("FTZ, fusion or custom arithmetic needs a separate contract")
    for values in (source, low, high):
        finite_bf16(values)
        if values.shape != (1, 128):
            raise ValueError("M1 K128 input box required")
    if not np.all(low <= source) or not np.all(source <= high):
        raise ValueError("candidate must belong to this declared reference/candidate hull")
    minus, plus = positive_difference(source, low), positive_difference(high, source)
    bp, bn, ba = (descriptor[key][None, :] for key in ("positive", "negative", "absolute"))
    if any(v.shape != (1, 128) or not np.isfinite(v).all() or np.any(v < 0) for v in (bp, bn, ba)):
        raise ValueError("finite nonnegative prepared weight summaries required")
    negative = upper_sum(upper_add(upper_product(minus, bp), upper_product(plus, bn)))[0]
    positive = upper_sum(upper_add(upper_product(plus, bp), upper_product(minus, bn)))[0]
    e = upper_sum(upper_product(np.maximum(minus, plus), ba))[0]
    s = upper_sum(upper_product(np.abs(source), ba))[0]
    if biased:
        s = upper_add(s, descriptor["bias"])
    elif descriptor["bias"] != 0:
        raise ValueError("nonzero bias omitted from the native graph")
    sh = upper_add(s, e)
    gh, gc = gamma_upper(130 + int(biased)), gamma_upper(38 + int(biased))
    # 2^-150 is not representable in FP32: use the full minimum subnormal.
    # Additions have no absolute underflow term under gradual underflow.
    kh = upper_product(np.float32(128) * SIGMA, upper_add(np.float32(1), gh))
    kc = upper_product(np.float32(128) * SIGMA, upper_add(np.float32(1), gc))
    rh = upper_add(upper_product(gh, sh), kh)
    rc = upper_add(upper_product(gc, s), kc)
    admitted_h = upper_add(upper_product(upper_add(np.float32(1), gh), sh), kh)
    admitted_c = upper_add(upper_product(upper_add(np.float32(1), gc), s), kc)
    if not np.isfinite([negative, positive, e, s, sh, rh, rc]).all():
        raise ValueError("source-bound overflow requires rejection or another representation")
    if admitted_h > SAFE_LIMIT or admitted_c > SAFE_LIMIT:
        raise ValueError("unexecuted reference/candidate intermediate overflow not excluded")
    radius = upper_add(rh, rc)
    return dict(negative=negative, positive=positive, error=e, source_sum=s, reference_sum=sh,
                gamma_h=gh, gamma_c=gc, underflow_h=kh, underflow_c=kc,
                round_h=rh, round_c=rc, round_total=radius,
                admission_h=admitted_h, admission_c=admitted_c,
                symmetric_radius=upper_add(e, radius))


def output_enclosures(raw, bounds):
    lower = endpoint_add(endpoint_add(raw, -bounds["negative"], upper=False),
                         -bounds["round_total"], upper=False)
    upper = endpoint_add(endpoint_add(raw, bounds["positive"], upper=True),
                         bounds["round_total"], upper=True)
    symmetric_low = endpoint_add(raw, -bounds["symmetric_radius"], upper=False)
    symmetric_high = endpoint_add(raw, bounds["symmetric_radius"], upper=True)
    return lower, upper, symmetric_low, symmetric_high
