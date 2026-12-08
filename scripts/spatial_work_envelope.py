"""Ideal resource-demand envelopes, not causal schedules or chip timings.

Taking maxima of independent work demands omits dependency, fill/drain,
buffering, weight setup and contention costs. Compare these conditional ideal
envelopes only with each other; their ratio is not a hardware speedup bound.
"""

from dataclasses import dataclass


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class Contract:
    source: str = "fp32"
    source_bytes: int = 256
    inverse_lanes: int = 4  # Zero: inverse shares the partial/bias arithmetic pool.
    query_units: int = 0  # Zero: free-controller control, not a physical resource.
    predictor: str = "cold"
    fixed_bits: int = 6

    def __post_init__(self):
        if (
            self.source not in ("fp32", "bf16", "packed")
            or type(self.source_bytes) is not int
            or self.source_bytes < 1
            or type(self.inverse_lanes) is not int
            or self.inverse_lanes < 0
            or type(self.query_units) is not int
            or self.query_units < 0
            or self.predictor not in ("cold", "last")
            or self.fixed_bits not in (5, 6, 7, 8)
        ):
            raise ValueError(
                "explicit positive service and supported source/query contracts required"
            )


def envelope(record, contract):
    values = record["source_values"]
    if contract.source == "packed":
        dense_bytes = record["fixed_packed_bytes"][str(contract.fixed_bits)]
        candidate_bytes = record["packed_source_bytes"]
    else:
        dense_bytes = candidate_bytes = values * (4 if contract.source == "fp32" else 2)
    source_dense = ceil_div(dense_bytes, contract.source_bytes)
    source_candidate = ceil_div(candidate_bytes, contract.source_bytes)
    dense = dict(
        source=source_dense,
        matrix=record["dense_matrix_vector_issues"],
        arithmetic=record["dense_fused_partial_bias_uops"],
        final_write=record["final_vectors"],
    )
    candidate = dict(
        source=source_candidate,
        matrix=record["retained_matrix_vector_issues"],
        arithmetic=record["retained_fused_partial_bias_uops"],
        final_write=record["final_vectors"],
    )
    inverse = record["inverse_add_uops"]
    if contract.inverse_lanes:
        candidate["inverse"] = ceil_div(inverse, contract.inverse_lanes)
    else:
        candidate["arithmetic"] += inverse
    if contract.query_units:
        candidate["controller"] = ceil_div(
            record["queries"][contract.predictor], contract.query_units
        )
    return dict(
        dense=max(dense.values()),
        candidate=max(candidate.values()),
        dense_demands=dense,
        candidate_demands=candidate,
    )
