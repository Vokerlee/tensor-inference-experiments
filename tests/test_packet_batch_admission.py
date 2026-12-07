from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packet_batch_admission import Block, admit


def test_metadata_placement_can_erase_a_compression_capacity_cliff():
    # Literal counterexample: compressed payload10% smaller, but removing only
    # four weight-metadata bytes lets the packed baseline fit the same batches.
    raw = [Block(1, 50, 0)] * 4
    small = [Block(1, 45, 0)] * 4
    config = dict(
        argument_capacity=202,
        result_capacity=10000,
        side_capacity=100,
        weight_bytes=104,
    )
    assert admit(raw, **config)["weight_reloads"] == 4
    assert admit(small, **config)["weight_reloads"] == 2
    config.update(weight_bytes=100, weight_side_bytes=4)
    assert admit(raw, **config)["weight_reloads"] == 2
    assert admit(small, **config)["weight_reloads"] == 2


def test_result_and_separate_metadata_capacities_remain_binding():
    blocks = [Block(128, 10, 10)] * 2
    common = dict(
        argument_capacity=1000,
        result_capacity=200000,
        side_capacity=100,
        weight_bytes=1,
    )
    assert admit(blocks, **common)["weight_reloads"] == 2
    common.update(result_capacity=1000000, side_capacity=15)
    assert admit(blocks, **common)["weight_reloads"] == 2
    common["side_capacity"] = 9
    assert not admit(blocks, **common)["feasible"]


def test_greedy_consecutive_prefixes_match_exhaustive_partition_minimum():
    # Independent exhaustive all ordered partitions; no permutation/bin-packing.
    for lengths in product((1, 3, 5), repeat=4):
        blocks = [Block(1, n, 0) for n in lengths]
        for capacity in (5, 6, 8, 10):
            result = admit(
                blocks,
                argument_capacity=capacity + 2,
                result_capacity=100000,
                side_capacity=0,
                weight_bytes=2,
            )
            costs = []
            for cuts in product((False, True), repeat=3):
                groups, current = [], 0
                for i, size in enumerate(lengths):
                    current += size
                    if i == 3 or cuts[i]:
                        groups.append(current)
                        current = 0
                if max(groups) <= capacity:
                    costs.append(len(groups))
            assert result["weight_reloads"] == min(costs)


def test_oversized_block_is_not_silently_split():
    assert not admit(
        [Block(1, 11, 0)],
        argument_capacity=10,
        result_capacity=10000,
        side_capacity=0,
        weight_bytes=0,
    )["feasible"]
    with pytest.raises(ValueError):
        admit(
            [],
            argument_capacity=10,
            result_capacity=10,
            side_capacity=0,
            weight_bytes=0,
        )
