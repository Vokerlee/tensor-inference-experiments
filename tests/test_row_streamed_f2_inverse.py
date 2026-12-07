from pathlib import Path
import sys
import weakref

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from row_streamed_f2_inverse import Geometry, RowInverse
from winograd_column_scatter import ColumnScatter


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("mode", ["early", "late"])
def test_current_graph_and_explicit_memory_accesses(groups, mode):
    rng = np.random.default_rng(42)
    values = np.ldexp(
        rng.normal(size=(groups, 16, 8, 128)).astype(np.float32),
        rng.integers(-20, 21, size=(groups, 16, 8, 128)),
    )
    c = RowInverse(Geometry(groups, 8, 4096, mode=mode))

    def factory(row, col, group):
        def writer(u, target):
            target[:] = values[group, 4 * row + col, u]

        return writer

    c.consume(factory)
    output = np.empty((8, 128, 2, 2), np.float32)
    c.commit(lambda y, x, u, v: output.__setitem__((u, slice(None), y, x), v))
    reference = ColumnScatter(
        groups=groups if mode == "early" else 1, windows=8, outputs=128
    )
    if mode == "early":
        for group in range(groups):
            for col in range(4):
                reference.push(group, col, values[group, np.arange(4) * 4 + col])
    else:
        sums = values[0].copy()
        for group in range(1, groups):
            np.add(sums, values[group], out=sums)
        for col in range(4):
            reference.push(0, col, sums[np.arange(4) * 4 + col])
    np.testing.assert_array_equal(
        output.view(np.uint32), reference.finish().view(np.uint32)
    )
    s = c.summary()
    assert (
        s["provider_contexts"] == 16 * groups and s["provider_rows"] == 16 * groups * 8
    )
    assert s["external_output_write_bytes"] == 4 * 8 * 128 * 4
    assert (
        s["result_vector_reads"] + s["result_vector_writes"]
        == ((32 * (groups - 1) + 72) if mode == "late" else 72 * groups) * 8
    )
    assert s["k_fp32_additions"] == (
        16 * (groups - 1) * 8 * 128 if mode == "late" else 0
    )
    assert (
        s["inverse_fp32_additions"]
        == (24 if mode == "late" else 28 * groups - 4) * 8 * 128
    )


def test_capacity_registers_failure_and_duplicate_commit_are_explicit():
    size = 7 * 4 * 128 * 4 + 1024 + 4096
    assert Geometry(2, 4, 4096, result_budget_bytes=size).reserved_bytes == size
    with pytest.raises(ValueError, match="budget"):
        Geometry(2, 4, 4096, result_budget_bytes=size - 1)
    c = RowInverse(Geometry(2, 4, 4096))
    with pytest.raises(ValueError):
        c.commit(lambda *args: None)
    with pytest.raises(ValueError, match="finite"):
        c.consume(lambda *args: lambda u, v: v.__setitem__(0, 0))
    assert c.summary()["state"] == "failed"
    with pytest.raises(ValueError, match="new"):
        c.consume(lambda *args: None)
    c = RowInverse(Geometry(1, 4, 4096))
    c.consume(lambda *args: lambda u, v: v.fill(0))
    c.commit(lambda *args: None)
    with pytest.raises(ValueError):
        c.commit(lambda *args: None)


def test_context_weights_are_released_before_next_bank_is_requested():
    references = []

    def factory(row, column, group):
        assert all(ref() is None for ref in references)
        bank = np.zeros(128, np.float32)
        references.append(weakref.ref(bank))

        def writer(window, target):
            target[:] = bank

        return writer

    c = RowInverse(Geometry(2, 4, 4096))
    c.consume(factory)
    assert len(references) == 32 and all(ref() is None for ref in references)
