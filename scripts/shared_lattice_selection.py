"""Complete current-source lattice selection through one shared bit decoder.

Numerical decisions match the direct three-query reference. The source maximum
still precedes the conversion. Candidate queries, score work and mode bytes
remain; neither a packed buffer nor reduced physical traffic is implemented.
"""

import numpy as np

from integer_microscale_source import base_exponents, source_inventory
from lattice_format_selection import (
    CERTIFIED,
    PROXY,
    encode as baseline_encode,
    select_encoding,
)
from lowbit_extension import Encoding
from quarter_lattice_source import encode as encode_carrier, queries


def encode(values, *, outputs, policy):
    if policy not in (PROXY, CERTIFIED):
        return baseline_encode(values, outputs=outputs, policy=policy)
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or type(outputs) is not int
        or outputs < 1
    ):
        raise ValueError("finite FP32 rows and full output width required")
    rows, width = x.shape
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(rows, -1, 256)
    maximum = np.max(np.abs(cells), axis=-1)
    active = maximum > 0
    exponent = base_exponents(maximum)
    carrier = encode_carrier(cells, exponent)
    candidates = queries(carrier)
    micro_maximum = np.abs(carrier).reshape(rows, -1, 8, 32).max(axis=-1)
    clipped = micro_maximum > 48 * candidates.factors.astype(np.int16)
    counts = source_inventory(x, candidates.fp4, candidates.factors, active, clipped)
    candidate = Encoding(candidates.fp4, exponent, active, counts)
    result = select_encoding(
        x,
        candidate,
        candidates.pot5,
        candidates.reference8,
        np.where(active, exponent + 3, 0).astype(np.int16),
        policy=policy,
    )
    # Legacy encoder visits count the three produced value queries. These new
    # fields separate a single full-source conversion from integer query work.
    result.counts.update(
        shared_source_bit_decodes=x.size,
        reference_padded_shared_source_bit_decodes=cells.size,
        shared_integer_candidate_values=2 * x.size,
        shared_integer_reference_values=x.size,
        shared_integer_microgroup_range_values=x.size,
        logical_shared_carrier_payload_bytes=sum(
            rows * ((10 * min(256, width - 256 * g) + 7) // 8)
            for g in range(cells.shape[1])
        ),
        reference_carrier_container_bytes=carrier.nbytes,
    )
    return result
