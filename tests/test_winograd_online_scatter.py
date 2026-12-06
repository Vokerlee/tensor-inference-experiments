from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_column_scatter import ColumnScatter
from winograd_online_scatter import OnlineColumnScatter


@pytest.mark.parametrize("outputs", [1, 7, 128])
def test_six_plane_retirement_preserves_reference_words_and_add_counts(outputs):
    groups, windows = 3, 5
    old = ColumnScatter(groups=groups, windows=windows, outputs=outputs)
    new = OnlineColumnScatter(groups=groups, windows=windows, outputs=outputs)
    rng = np.random.default_rng(outputs)
    for k in range(groups):
        for j in range(4):
            values = rng.normal(size=(4, windows, outputs)).astype(np.float32)
            values[:, 0] = np.float32(-0.0)
            values[1, 0] = np.float32(0.0)
            old.push(k, j, values)
            for i in range(4):
                for m in range(windows):
                    new.push(k, j, i, m, values[i, m])
    np.testing.assert_array_equal(
        new.finish().view(np.uint32), old.finish().view(np.uint32)
    )
    assert new.scalar_additions == old.scalar_additions
    assert new.retained_bytes == 6 * windows * outputs * 4
    assert new.calls == groups * 16 * windows


def test_order_finite_and_retirement_panel_contracts():
    value = np.zeros(7, np.float32)
    collector = OnlineColumnScatter(groups=1, windows=2, outputs=7)
    for tag in ((0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 0, 0)):
        with pytest.raises(ValueError):
            collector.push(*tag, value)
    with pytest.raises(ValueError):
        collector.finish()
    value[0] = np.nan
    with pytest.raises(ValueError):
        collector.push(0, 0, 0, 0, value)
    with pytest.raises(ValueError):
        OnlineColumnScatter(groups=1, windows=1, outputs=129)
