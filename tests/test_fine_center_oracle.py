from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fine_center_oracle import admit


def test_fifteen_extreme_pairs_match_exhaustive_integer_center_search():
    rng = np.random.default_rng(413)
    rows = rng.integers(-510, 511, (1, 64, 16), dtype=np.int32)
    result = admit(rows)
    for index in np.ndindex(rows.shape[:-1]):
        q = rows[index]
        candidates = np.arange(-383, 384, dtype=np.int32)
        high = (q[None] - candidates[:, None] + 128) // 256
        legal = np.abs(high).max(axis=-1) <= 1
        degrees = np.count_nonzero(high, axis=-1)
        best = degrees[legal].min(initial=5)
        assert int(result.degrees[index]) == min(5, best)
        if result.admissible[index]:
            selected_high = (q - int(result.centers[index]) + 128) // 256
            assert np.abs(selected_high).max() <= 1
            assert np.count_nonzero(selected_high) == best


def test_dense_middle_cluster_is_admitted_and_permutations_preserve_degree():
    values = np.array([0] + [251] * 127 + [260] * 127 + [510], np.int32).reshape(
        1, 1, 256
    )
    direct = admit(values)
    reversed_ = admit(values[..., ::-1])
    assert direct.degrees.item() == 2
    np.testing.assert_array_equal(direct.degrees, reversed_.degrees)
    np.testing.assert_array_equal(direct.centers, reversed_.centers)


def test_invalid_domain_is_rejected():
    with pytest.raises(ValueError):
        admit(np.full((1, 1, 8), 511, np.int32))
