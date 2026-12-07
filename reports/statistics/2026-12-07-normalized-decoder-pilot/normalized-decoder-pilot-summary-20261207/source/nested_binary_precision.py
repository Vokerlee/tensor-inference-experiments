"""Established binary scales and round-to-odd for shared A8/A9 source queries.

One current-row absolute maximum selects fine step2**E containing |x|/254.
Coarse step is2**(E+1). One eleven-bit RTO carrier provides both exact RNE
queries; neither code is obtained by rounding the other. This changes the
quantization grids relative to arbitrary-step controls and may reduce quality.
"""

from dataclasses import dataclass

import numpy as np

from quarter_lattice_source import encode, round_shift
from winograd_precision_control import Encoding


@dataclass(frozen=True)
class Prepared:
    coarse: Encoding
    fine: Encoding
    exponents: np.ndarray
    carrier: np.ndarray
    statistics: dict


def prepare(values):
    """Prepare two binary grids with one FP32 bit decode per source value.

    Exponent selection below is a reference for a bounded hardware observer;
    it is not synthesized logic. NumPy code/carrier arrays are not packed.
    """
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
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / 254, 1)
    fraction, exponent = np.frexp(ideal)
    exponent = np.maximum(exponent - (fraction == 0.5), -125)
    if np.any(exponent > 120):
        raise ValueError("source cannot fit the admitted finite binary scale domain")
    exponent = exponent.astype(np.int16)
    fine_step = np.ldexp(np.ones(maximum.shape, np.float32), exponent)
    coarse_step = np.ldexp(fine_step, 1)
    assert np.all(fine_step.astype(np.float64) * 254 >= maximum)
    carrier = encode(x, exponent, maximum=254)
    fine_codes = round_shift(carrier, 2, maximum=254).astype(np.int32)
    coarse_codes = round_shift(carrier, 3, maximum=254).astype(np.int32)
    assert np.abs(fine_codes).max() <= 254 and np.abs(coarse_codes).max() <= 127
    rows = maximum.size
    return Prepared(
        Encoding(coarse_codes, coarse_step),
        Encoding(fine_codes, fine_step),
        exponent,
        carrier,
        dict(
            observed_source_values=x.size,
            fp32_bit_decoded_values=x.size,
            integer_query_values=2 * x.size,
            actual_carrier_container_bytes=carrier.nbytes,
            proposed_packed_carrier_bytes=rows * ((11 * x.shape[-1] + 7) // 8),
            proposed_exponent_bytes=rows,
            source_rows=rows,
            scale_domain=[-125, 120],
            limitations="Counts exclude comparator/shift area, source hold, ready timing, ports and physical packing. Both integer queries execute. No target energy or speed is established.",
        ),
    )
