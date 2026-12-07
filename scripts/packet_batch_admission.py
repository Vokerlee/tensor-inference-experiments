"""Consecutive encoded-block admission for a declared all-K weight cache.

No reordering, future-value prediction or tensor computation. The producer
must have encoded each candidate block before admission. This is a capacity
model, not a realizable bank/port schedule. Separate metadata is real additional
storage whose capacity and peak reservation are explicit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    rows: int
    argument_bytes: int
    side_bytes: int


def admit(
    blocks,
    *,
    argument_capacity,
    result_capacity,
    side_capacity,
    weight_bytes,
    weight_side_bytes=0,
    output_columns=128,
):
    """Maximal consecutive prefixes; existing blocks cannot be split or moved."""
    if (
        not blocks
        or any(
            type(v) is not int or v < 0
            for v in (
                argument_capacity,
                result_capacity,
                side_capacity,
                weight_bytes,
                weight_side_bytes,
                output_columns,
            )
        )
        or output_columns < 1
    ):
        raise ValueError(
            "nonempty blocks and explicit nonnegative integer capacities required"
        )
    if any(
        type(b.rows) is not int
        or b.rows < 1
        or type(b.argument_bytes) is not int
        or b.argument_bytes < 0
        or type(b.side_bytes) is not int
        or b.side_bytes < 0
        for b in blocks
    ):
        raise ValueError(
            "positive row counts and nonnegative block byte lengths required"
        )
    batches = []
    first = 0
    while first < len(blocks):
        rows = data = side = 0
        end = first
        while end < len(blocks):
            block = blocks[end]
            next_rows, next_data, next_side = (
                rows + block.rows,
                data + block.argument_bytes,
                side + block.side_bytes,
            )
            # FP32 accumulated output plus two M128 LOW/HIGH scratch planes.
            result = next_rows * output_columns * 4 + 2 * min(128, next_rows) * 128 * 4
            if (
                weight_bytes + next_data > argument_capacity
                or result > result_capacity
                or weight_side_bytes + next_side > side_capacity
            ):
                break
            rows, data, side = next_rows, next_data, next_side
            end += 1
        if end == first:
            return dict(feasible=False, failed_block=first)
        batches.append(
            dict(
                first=first,
                stop=end,
                rows=rows,
                argument_bytes=weight_bytes + data,
                result_bytes=rows * output_columns * 4 + 2 * min(128, rows) * 128 * 4,
                side_bytes=weight_side_bytes + side,
            )
        )
        first = end
    return dict(feasible=True, weight_reloads=len(batches), batches=batches)
