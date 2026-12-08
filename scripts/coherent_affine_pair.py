"""Bounded affine coherent pair encoding and coded-weight-sum restoration.

No clipping, retry, extra matrix product or original-weight correction is used.
Centers/range rules are experimental controls; their physical implementation
and advantage over established centering methods remain separate questions.
"""

from dataclasses import dataclass

import numpy as np

from coherent_affine_range import observe, plan


@dataclass(frozen=True)
class AffineEncoding:
    codes: tuple
    steps: np.ndarray
    centers: np.ndarray
    plans: tuple
    work: dict


def quantize(values, steps, centers, sign):
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.complex64
        or values.ndim != 2
        or not len(values)
        or not 1 <= values.shape[1] <= 256
        or not np.isfinite(values).all()
        or steps.dtype != np.float32
        or steps.shape != (len(values),)
        or not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
        or centers.dtype != np.int8
        or centers.shape != (len(values), 2)
        or np.any(centers == -128)
        or type(sign) is not int
        or sign not in (-1, 1)
    ):
        raise ValueError(
            "finite complex rows, normal steps and bounded centers required"
        )
    with np.errstate(over="ignore"):
        real = np.rint(values.real / steps[:, None])
        imag = np.rint(values.imag / steps[:, None])
    if (
        not np.isfinite(real).all()
        or not np.isfinite(imag).all()
        or np.any(abs(real) > 254)
        or np.any(abs(imag) > 254)
    ):
        raise ValueError(
            "represented original codes must fit the bounded integer contract"
        )
    # Integer translation follows RNE; moving the center before RNE can change
    # tie parity and the represented grid value for an odd center.
    qr = real.astype(np.int32) - centers[:, 0, None].astype(np.int32)
    qi = imag.astype(np.int32) - centers[:, 1, None].astype(np.int32)
    combined = qr + qi if sign == 1 else qr - qi
    if any(np.abs(value).max(initial=0) > 127 for value in (qr, qi, combined)):
        raise ValueError(
            "both components and signed combination must fit symmetric INT8"
        )
    return tuple(value.astype(np.int8) for value in (qr, qi, combined))


def encode(values, *, method="joint", sign=-1):
    summaries = observe(values, sign)
    means = (
        np.stack(
            (
                values.real.astype(np.float64).mean(axis=-1),
                sign * values.imag.astype(np.float64).mean(axis=-1),
            ),
            axis=-1,
        )
        if method == "mean"
        else [None] * len(values)
    )
    plans = tuple(
        plan(summary, method=method, means=mean)
        for summary, mean in zip(summaries, means, strict=True)
    )
    steps = np.asarray([item["step"] for item in plans], np.float32)
    centers = np.asarray(
        [(item["centers"][0], sign * item["centers"][1]) for item in plans], np.int8
    )
    codes = quantize(values, steps, centers, sign)
    size, rows, channels = values.size, len(values), values.shape[1]
    return AffineEncoding(
        codes,
        steps,
        centers,
        plans,
        dict(
            observer_signed_combination_additions=size,
            observer_range_comparisons=6 * rows * (channels - 1),
            observer_mean_additions=2 * rows * (channels - 1)
            if method == "mean"
            else 0,
            observer_mean_scalar_divisions=2 * rows if method == "mean" else 0,
            scalar_candidate_checks=sum(
                item["scalar_candidate_checks"] for item in plans
            ),
            scalar_candidate_checks_max=max(
                item["scalar_candidate_checks"] for item in plans
            ),
            scalar_divisions=2 * size,
            scalar_roundings=2 * size,
            integer_center_subtractions=2 * size,
            integer_code_combination_additions=size,
            source_code_values=3 * size,
            source_scale_values=rows,
            source_center_values=2 * rows,
            source_center_payload_bytes=centers.nbytes,
            nonzero_center_components=int(np.count_nonzero(centers)),
        ),
    )


def restore(real, imag, centers, weight_sums):
    """Four possible integer scalar-vector corrections before alpha then beta.

    Callers supply sums of QUANTIZED weight components. Replacing them with
    original-weight sums is a different numerical/cost control.
    """
    bound = 2 * 256 * 127**2
    if (
        real.dtype != np.int32
        or imag.dtype != np.int32
        or real.ndim != 2
        or real.shape != imag.shape
        or not len(real)
        or not 1 <= real.shape[1] <= 128
        or np.any(abs(real.astype(np.int64)) > bound)
        or np.any(abs(imag.astype(np.int64)) > bound)
        or centers.dtype != np.int8
        or centers.shape != (len(real), 2)
        or np.any(centers == -128)
        or weight_sums.dtype != np.int16
        or weight_sums.shape != (2, real.shape[1])
        or np.any(abs(weight_sums.astype(np.int32)) > 256 * 127)
    ):
        raise ValueError(
            "bounded integer prefixes, centers and coded-weight sums required"
        )
    result_r, result_i = real.copy(), imag.copy()
    sr, si = weight_sums.astype(np.int32)
    # Each nonzero center contributes to both outputs. No return or correction
    # is inferred absent solely from a zero original matrix product.
    for component in (0, 1):
        selected = np.flatnonzero(centers[:, component])
        if not len(selected):
            continue
        value = centers[selected, component, None].astype(np.int32)
        if component == 0:
            result_r[selected] += value * sr
            result_i[selected] += value * si
        else:
            result_r[selected] -= value * si
            result_i[selected] += value * sr
    # Every intermediate is bounded by the initial prefix bound plus two
    # 127*32512 terms:16,516,096, below2^24 and well inside INT32.
    if any(np.abs(value).max(initial=0) >= 2**24 for value in (result_r, result_i)):
        raise ValueError("affine correction exceeded exact-integer FP32 range")
    vectors = 2 * int(np.count_nonzero(centers))
    return (
        result_r,
        result_i,
        dict(
            correction_vector_multiplies=vectors,
            correction_vector_additions=vectors,
            correction_scalar_multiplies=vectors * real.shape[1],
            correction_scalar_additions=vectors * real.shape[1],
            padded_correction_components=128 * vectors,
            prepared_weight_sum_payload_bytes=weight_sums.nbytes,
        ),
    )
