"""Shared arbitrary-scale source queries for complete-decoder controls.

Even fixed8 prepares both queries as a matched frontend control. The reference
retains full arrays; summed container bytes are visits, not peak memory or SRAM
traffic. Floating normalization remains an explicitly paid operation.
"""

import numpy as np

from array_evidence_audit import array_identity
from one_sided_post_precision import split256
from opportunistic_precision import select_refinement
from shared_normalization_source import prepare


POLICIES = {"normalized8": 0, "normalized9-s4": 4, "normalized9-s8": 8}
FRONTEND_COUNTS = (
    "reciprocal_values",
    "fp32_normalization_products",
    "normalized_fp32_bit_decoded_values",
    "integer_query_values",
    "actual_carrier_container_bytes",
    "proposed_packed_carrier_bytes",
    "reference_normalized_array_bytes",
    "reference_candidate_code_bytes",
    "source_rows",
)


def encode_source(values, *, mode, record_rows=False):
    if mode not in POLICIES or type(record_rows) is not bool:
        raise ValueError("a declared normalized source mode required")
    prepared = prepare(values)
    encoding = select_refinement(
        prepared.coarse, prepared.fine, threshold=POLICIES[mode]
    )
    count = encoding.steps.size
    statistics = dict(
        precision=array_identity(encoding.precision),
        coarse_scales=array_identity(prepared.coarse.steps),
        reciprocals=array_identity(prepared.reciprocals),
        selection=encoding.statistics,
        frontend=prepared.statistics,
        actual_encoding_values=values.size,
        source_header_logical_bytes=count * (4 if mode == "normalized8" else 5),
        source_header_reference_bytes=5 * count,
        source_sparse_count_and_entry_bytes=2
        * encoding.statistics["sparse_high_entries"],
    )
    rows = None
    if record_rows:
        low, high = split256(encoding.codes)
        _, fine_high = split256(prepared.fine.codes)
        rows = dict(
            selected_degree=np.count_nonzero(high, axis=-1).astype(np.uint8),
            candidate_degree=np.count_nonzero(fine_high, axis=-1).astype(np.uint16),
            live=np.any(low != 0, axis=-1).astype(np.uint8),
        )
        statistics["row_identities"] = {
            key: array_identity(value) for key, value in rows.items()
        }
        for field, length in (("selected_degree", 9), ("candidate_degree", 257)):
            statistics[field + "_histogram"] = np.bincount(
                rows[field].ravel(), minlength=length
            ).tolist()
    return encoding, statistics, rows
