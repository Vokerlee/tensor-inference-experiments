"""Actual bounded arrays, exhaustive admission and semantic cache order."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import execution_order
from complex_winograd import ORBITS
from convolution_residency import Context, Contract, events, ordered_references
from ordered_column_inverse import COLUMNS, OrderedColumnInverse
from ordered_column_storage import (
    execution_keys,
    footprint,
    maximum_cohort,
    spatial_accesses,
)
from typed_convolution_storage import ResultLayout, footprint as global_footprint


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("rowwise", [False, True])
def test_bytes_match_actual_arrays_and_exhaustive_admission(format, rowwise):
    layout, contract = ResultLayout("complex46", format), Contract(700000, 900000)
    inverse = OrderedColumnInverse(3, 7, format, rowwise=rowwise)
    for column in COLUMNS:
        inverse.begin(column)
        inverse.finish()
    _, sizes = inverse.result()
    use = footprint(layout, 257, 7, 3, 4, contract, rowwise=rowwise)
    assert (
        use["result"]["coordinate_owned_bytes"]
        + use["result"]["inverse_workspace_bytes"]
        == sizes["peak_internal_result_workspace_bytes"]
    )
    old = global_footprint(layout, 257, 7, 3, 4, contract)
    assert use["argument"] == old["argument"]
    for key in old["result"]:
        if key not in ("coordinate_owned_bytes", "inverse_workspace_bytes"):
            assert use["result"][key] == old["result"][key]
    actual = maximum_cohort(layout, 257, 129, 128, 4, contract, rowwise=rowwise)
    for rows in range(1, 129):
        use = footprint(layout, 257, 129, rows, 4, contract, rowwise=rowwise)
        fits = (
            use["argument_peak_bytes"] <= contract.argument_bytes
            and use["result_peak_bytes"] <= contract.result_bytes
        )
        assert fits == (rows <= actual)
    assert spatial_accesses(3, 7) == dict(
        spatial_partial_read_bytes=4704,
        spatial_partial_write_bytes=6048,
        spatial_final_read_bytes=1344,
    )


def test_context_permutation_matches_native_descriptor_without_renaming_k():
    pieces, index = {}, 0
    for i, j, pair in ORBITS:
        count = 1 if pair == (i, j) else 3
        pieces[i, j] = tuple(range(index, index + count))
        index += count
    contexts = tuple(
        Context(panel, group, order, 1, 1, np.ones(3, np.uint8))
        for panel in (0, 128)
        for group in (0, 256, 512)
        for order in range(46)
    )
    expected = tuple(
        (panel, group, piece)
        for panel in (0, 128)
        for _, group, orbits in execution_order(513, "ordered-column")
        for i, j, _ in orbits
        for piece in pieces[i, j]
    )
    assert execution_keys(contexts) == expected
    indices = ordered_references(contexts, 3, execution_keys=expected)
    assert (
        tuple(
            (contexts[i].panel, contexts[i].group, contexts[i].order) for i in indices
        )
        == expected
    )
    # Actual order changes a sparse-cache trace without changing semantic IDs.
    tiny = tuple(
        Context(0, group, order, 1, 1, np.asarray(rows, np.uint8))
        for group, order, rows in (
            (0, 0, [1, 1]),
            (0, 1, [1, 0]),
            (256, 0, [0, 1]),
        )
    )
    first = events("complex46", tiny, 1, 1, "lru")
    changed = events(
        "complex46",
        tiny,
        1,
        1,
        "lru",
        execution_keys=((0, 0, 1), (0, 0, 0), (0, 256, 0)),
    )
    assert first["array_vectors"] == changed["array_vectors"] == 4
    assert first["pe_program_events"] == 4
    assert changed["pe_program_events"] == 3
    for wrong in (expected[:-1], (*expected[:-1], expected[0])):
        with pytest.raises(ValueError):
            ordered_references(contexts, 3, execution_keys=wrong)
