"""Conservative FP16 state exponents from information preceding a new product.

The norm bound and power-of-two scaling are standard. This candidate replaces
new-output range selection with current source headers, weight-only metadata
and a reduction of the prefetched OLD state. No learned/calibrated predictor,
receiving product, new-output maximum or claim of physical timing is involved.
Validation scans in encode() are offline evidence checks, not controller work.
"""

from dataclasses import dataclass

import numpy as np

from partial_state_storage import Stored, decode


@dataclass(frozen=True)
class WeightBound:
    maximum_column_l1: int
    maximum_scale: np.float32

    @property
    def aligned_metadata_bytes(self):
        # U16 L1 maximum, F32 scale maximum, two declared padding bytes.
        return 8


def prepare_weight_bound(codes, scales):
    if (
        codes.dtype != np.int8
        or codes.shape != (256, 128)
        or scales.dtype != np.float32
        or scales.shape != (128,)
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("K256/N128 I8 weights and finite positive F32 scales required")
    maximum = int(np.abs(codes.astype(np.int32)).sum(axis=0).max())
    return WeightBound(maximum, np.max(scales))


@dataclass(frozen=True)
class Header:
    bound: np.ndarray
    exponents: np.ndarray


def predict(
    *, source_steps, centers, refined, weight, previous=None, previous_bound=None
):
    rows = len(source_steps)
    if (
        source_steps.dtype != np.float32
        or source_steps.shape != (rows,)
        or not 1 <= rows <= 256
        or centers.dtype != np.int16
        or centers.shape != (rows,)
        or refined.dtype != np.bool_
        or refined.shape != (rows,)
        or not np.isfinite(source_steps).all()
        or np.any(source_steps <= 0)
        or np.any(np.abs(centers.astype(np.int32)) > 383)
        or not isinstance(weight, WeightBound)
        or not 0 <= weight.maximum_column_l1 <= 32768
        or not np.isfinite(weight.maximum_scale)
        or weight.maximum_scale <= 0
    ):
        raise ValueError("bounded source headers and weight-only metadata required")
    if previous_bound is not None:
        if (
            previous is not None
            or previous_bound.dtype != np.float32
            or previous_bound.shape != (rows,)
            or not np.isfinite(previous_bound).all()
            or np.any(previous_bound < 0)
        ):
            raise ValueError(
                "a finite nonnegative old bound without decoded state required"
            )
        old_maximum = previous_bound
    elif previous is None:
        old_maximum = np.zeros(rows, np.float32)
    else:
        if (
            previous.dtype != np.float32
            or previous.shape != (rows, 128)
            or not np.isfinite(previous).all()
        ):
            raise ValueError("finite decoded OLD state required")
        old_maximum = np.max(np.abs(previous), axis=-1)
    center = centers.astype(np.int32)
    q = np.where(refined, 510, np.maximum(np.abs(center - 128), np.abs(center + 127)))
    if np.any((~refined) & (q > 255)):
        raise ValueError("coarse query bounds exceed the established domain")
    # Integer magnitude <=510*32768<2^24, then the actual source-before-weight
    # F32 multiplication order. RNE monotonicity bounds each computed value.
    integer_bound = q * weight.maximum_column_l1
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        group_bound = integer_bound.astype(np.float32) * source_steps
        group_bound = group_bound * weight.maximum_scale
        bound = np.add(old_maximum, group_bound, dtype=np.float32)
    if not np.isfinite(bound).all():
        raise OverflowError("early bound is not finite; no free raw escape")
    _, exponent = np.frexp(bound)
    exponents = np.where(bound > 0, exponent - 15, 0).astype(np.int16)
    return Header(bound, exponents)


def encode(values, header):
    if (
        values.dtype != np.float32
        or values.ndim != 2
        or values.shape[1] != 128
        or header.bound.shape != (len(values),)
        or header.exponents.shape != (len(values),)
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite N128 F32 state and its precomputed header required")
    if np.any(np.abs(values).max(axis=-1) > header.bound):
        raise ValueError("offline envelope check failed")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        half = np.ldexp(values, -header.exponents[:, None]).astype(np.float16)
    result = Stored("early-scaled-fp16", half, header.exponents.copy())
    decode(result)
    return result
