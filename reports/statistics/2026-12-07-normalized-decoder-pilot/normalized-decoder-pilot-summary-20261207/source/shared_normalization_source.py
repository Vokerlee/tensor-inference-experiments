"""One paid FP32 normalization and a shared carrier for nested A8/A9 grids.

Sc is a current containing symmetric8 scale; Sf=Sc/2. Codes follow an explicit
reciprocal/multiply contract, not the historical independently divided grids.
Established round-to-odd preserves both queries of the normalized FP32 value.
NumPy containers and validation scans are not a physical streaming pipeline.
"""

from dataclasses import dataclass

import numpy as np

from producer_affine_quant import containing_steps
from quarter_lattice_source import encode, round_shift
from winograd_precision_control import Encoding


@dataclass(frozen=True)
class Prepared:
    coarse: Encoding
    fine: Encoding
    reciprocals: np.ndarray
    carrier: np.ndarray
    statistics: dict


def _source(values):
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 3
        or min(x.shape) < 1
        or not 1 <= x.shape[-1] <= 256
        or not np.isfinite(x).all()
    ):
        raise ValueError("finite FP32 plane/row/K source with K<=256 required")
    maximum = (x.view(np.uint32) & np.uint32(0x7FFFFFFF)).max(axis=-1).view(np.float32)
    return x, maximum


def _encode(values, maximum, scales):
    scales = np.asarray(scales)
    if (
        scales.dtype != np.float32
        or scales.shape != values.shape[:-1]
        or not np.isfinite(scales).all()
        or np.any(scales < 2 * np.finfo(np.float32).tiny)
        or np.any(scales.astype(np.float64) * 127 < maximum)
    ):
        raise ValueError(
            "containing FP32 Sc and normal Sf=Sc/2 required; retain a fallback"
        )
    # This one-ULP decrement is explicit even when the reciprocal was exact.
    # It avoids a per-row FP64 reciprocal comparison in the proposed pipeline.
    reciprocal = np.nextafter(
        np.divide(np.ones(scales.shape, np.float32), scales), np.float32(0)
    )
    doubled = np.ldexp(reciprocal, 1)
    if not np.isfinite(doubled).all() or np.any(reciprocal < np.finfo(np.float32).tiny):
        raise ValueError("normal reciprocal and finite doubled reciprocal required")
    normalized = np.multiply(values, reciprocal[..., None], dtype=np.float32)
    assert np.abs(normalized).max() <= 127
    carrier = encode(normalized, np.full(scales.shape, -1, np.int16), maximum=254)
    coarse = round_shift(carrier, 3, maximum=254).astype(np.int32)
    fine = round_shift(carrier, 2, maximum=254).astype(np.int32)
    assert np.abs(coarse).max() <= 127 and np.abs(fine).max() <= 254
    count = scales.size
    return Prepared(
        Encoding(coarse, scales),
        Encoding(fine, np.ldexp(scales, -1)),
        reciprocal,
        carrier,
        dict(
            current_range_values=values.size,
            reciprocal_values=count,
            fp32_normalization_products=values.size,
            normalized_fp32_bit_decoded_values=values.size,
            integer_query_values=2 * values.size,
            actual_carrier_container_bytes=carrier.nbytes,
            proposed_packed_carrier_bytes=count * ((11 * values.shape[-1] + 7) // 8),
            reference_normalized_array_bytes=normalized.nbytes,
            reference_candidate_code_bytes=coarse.nbytes + fine.nbytes,
            source_rows=count,
            limitations="Counts exclude observer circuit cost, validation scans, holding until Sc is known, physical packing/ports and receiving work. One FP32 product per value and two integer queries remain paid.",
        ),
    )


def from_scales(values, scales):
    """Use explicit containing scales; useful for independent semantic controls."""
    values, maximum = _source(values)
    return _encode(values, maximum, scales)


def prepare(values):
    """Observe current absmax once; compute Sc per row without encoding twice.

    The existing accurate containing-scale helper does FP64 reference work per
    row. A target implementation needs its own declared upward-scale arithmetic.
    """
    values, maximum = _source(values)
    _, scales = containing_steps(maximum.astype(np.float64), 127, False)
    return _encode(values, maximum, scales)
