"""Conditional weight-stationary payload bounds, without latency or energy."""

from dataclasses import dataclass
from math import ceil, prod


@dataclass(frozen=True)
class MatrixShape:
    rows: int
    contraction: int
    columns: int

    @classmethod
    def from_linear(cls, record: dict) -> "MatrixShape":
        source, result = record["input_shape"], record["output_shape"]
        if source[:-1] != result[:-1]:
            raise ValueError("a linear operation must preserve its leading dimensions")
        shape = cls(prod(source[:-1]), source[-1], result[-1])
        if min(shape.rows, shape.contraction, shape.columns) < 1:
            raise ValueError("positive matrix dimensions are required")
        if shape.rows * shape.contraction * shape.columns != record["macs"]:
            raise ValueError("recorded MAC count differs from the linear shape")
        return shape


def logical_payload(shape: MatrixShape, operand_bytes: int, requests: int) -> dict:
    """One read of each source/weight and one FP32 output per linear call."""
    m, k, n = shape.rows, shape.contraction, shape.columns
    weights = k * n * operand_bytes
    independent = m * k * operand_bytes + m * n * 4
    return {"weight_bytes_per_call": weights,
            "unshared_bytes_per_call": independent,
            "separate_bytes": requests * (weights + independent),
            "pooled_bytes": weights + requests * independent,
            "saved_bytes": (requests - 1) * weights}


def panel_payload(shape: MatrixShape, operand_bytes: int, requests: int,
                  argument_bytes: int, result_bytes: int) -> dict:
    """A declared single-buffer WS schedule; full padded ports are charged.

    One weight tile remains resident for a cohort of M rows. A result panel
    remains resident across K tiles. Pooling requests is an optimistic choice,
    without accounting for their arrival/dependency constraints.
    """
    k_tile, n_tile = 256 // operand_bytes, 128
    weight_tile = k_tile * n_tile * operand_bytes
    row_capacity = min((argument_bytes - weight_tile) // 256, result_bytes // 512)
    if row_capacity < 1:
        raise ValueError("buffers cannot hold one weight tile and one result row")
    tiles = ceil(shape.contraction / k_tile) * ceil(shape.columns / n_tile)
    separate_cohorts = requests * ceil(shape.rows / row_capacity)
    pooled_cohorts = ceil(requests * shape.rows / row_capacity)
    weight_separate = tiles * separate_cohorts * weight_tile
    weight_pooled = tiles * pooled_cohorts * weight_tile
    # Each partial leaves the array as 128 FP32 scalars, even for an N tail.
    lhs_bytes = tiles * requests * shape.rows * 256
    return_bytes = tiles * requests * shape.rows * 512
    return {"k_tile": k_tile, "n_tile": n_tile, "weight_tile_bytes": weight_tile,
            "row_capacity": row_capacity, "matrix_tiles": tiles,
            "separate_cohorts": separate_cohorts, "pooled_cohorts": pooled_cohorts,
            "weight_separate_bytes": weight_separate, "weight_pooled_bytes": weight_pooled,
            "lhs_bytes": lhs_bytes, "fp32_return_bytes": return_bytes,
            "separate_bytes": weight_separate + lhs_bytes + return_bytes,
            "pooled_bytes": weight_pooled + lhs_bytes + return_bytes,
            "saved_bytes": weight_separate - weight_pooled}


def summarize(records: list[dict], field: str) -> dict:
    selected = [record[field] for record in records]
    total = {key: sum(row[key] for row in selected)
             for key in ("separate_bytes", "pooled_bytes", "saved_bytes")}
    total["saved_fraction"] = total["saved_bytes"] / total["separate_bytes"]
    assert total["separate_bytes"] - total["pooled_bytes"] == total["saved_bytes"]
    return total


def streamed_weight_payload(shape: MatrixShape, operand_bytes: int, requests: int,
                            row_capacity: int) -> dict:
    """K-outer alternative: retain weights, fully spill a nonresident panel.

    This is an explicit alternative, not a minimum-spill schedule. Partial
    output reads and writes are additional general-memory traffic; they are
    not silently combined with the array's fixed output port.
    """
    kt = 256 // operand_bytes
    k_tiles = ceil(shape.contraction / kt)
    n_tiles = ceil(shape.columns / 128)
    weight_bytes = k_tiles * n_tiles * 32768
    rows = requests * shape.rows

    def spill(count: int) -> int:
        return (2 * count * 512 * (k_tiles - 1) * n_tiles
                if count > row_capacity else 0)

    separate_spill, pooled_spill = requests * spill(shape.rows), spill(rows)
    # One N128 panel is staged at a time; other model state is not reserved.
    separate_capacity = shape.rows * 512 if separate_spill else 0
    pooled_capacity = rows * 512 if pooled_spill else 0
    saved_programming = (ceil(rows / row_capacity) - 1) * weight_bytes
    return {"weight_separate_bytes": requests * weight_bytes,
            "weight_pooled_bytes": weight_bytes,
            "separate_general_partial_bytes": separate_spill,
            "pooled_general_partial_bytes": pooled_spill,
            "separate_general_reservation_bytes": separate_capacity,
            "pooled_general_reservation_bytes": pooled_capacity,
            "weight_programming_saved_against_pooled_resident": saved_programming,
            "extra_partial_bytes_against_pooled_resident": pooled_spill,
            "programming_to_general_price_threshold": (
                pooled_spill / saved_programming if saved_programming > 0 else None)}
