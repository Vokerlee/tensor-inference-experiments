from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_column_lifetime import inverse_columns
from winograd_column_scatter import ColumnScatter, assemble_tiles


def consume(values):
    groups, _, _, windows, outputs = values.shape
    result = ColumnScatter(groups=groups, windows=windows, outputs=outputs)
    for k in range(groups):
        for j in range(4):
            result.push(k, j, values[k, :, j])
    return result


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_fixed_scatter_graph_work_and_real_arithmetic(groups):
    # Small exact integers keep all associations exactly representable.
    v = (
        np.random.default_rng(42)
        .integers(-16, 17, (groups, 4, 4, 8, 3))
        .astype(np.float32)
    )
    scatter = consume(v)
    actual = scatter.finish()
    expected = inverse_columns(
        lambda i, j, k: v[k, i, j], groups=groups, windows=8, outputs=3
    )
    np.testing.assert_array_equal(actual, expected)
    assert scatter.scalar_additions == (28 * groups - 4) * 8 * 3
    assert assemble_tiles(actual).shape == (2, 3, 4, 4)


def test_moving_inverse_changes_fp32_association_even_with_identical_products():
    v = np.zeros((2, 4, 4, 4, 1), np.float32)
    v[0, 0, 0] = 1e20
    v[0, 1, 0] = -1e20
    v[1, 0, 0] = 3
    early = consume(v).finish()
    late = inverse_columns(lambda i, j, k: v[k, i, j], groups=2, windows=4, outputs=1)
    assert early[0, 0, 0, 0] == 3 and late[0, 0, 0, 0] == 0


def test_reject_incomplete_duplicate_or_nonfinite_contributions():
    c = ColumnScatter(groups=1, windows=4, outputs=1)
    with pytest.raises(ValueError):
        c.finish()
    p = np.zeros((4, 4, 1), np.float32)
    c.push(0, 0, p)
    with pytest.raises(ValueError):
        c.push(0, 0, p)
    p[0] = np.inf
    with pytest.raises(ValueError):
        c.push(0, 1, p)
