from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_contiguous_high import contexts, observe


def test_cfg_k_and_tile_boundaries_are_independent():
    high = np.zeros((2, 128, 2, 256), np.uint8)
    rows = list(contexts(high, 32))
    assert len(rows) == 16
    assert sum(len(row[2]) for row in rows) == 512
    assert {(b, k, int(i[0])) for b, k, i, _ in rows} == {(b, k, start) for b in range(2) for k in range(2) for start in (0, 32, 64, 96)}
    sampled = list(contexts(high, 4, sampled=True))
    assert [(b, k, i.tolist()) for b, k, i, _ in sampled] == [(0, 0, [0, 85]), (0, 1, [0, 85]), (1, 0, [42, 127]), (1, 1, [42, 127])]


def test_contiguous_repeated_rows_reuse_but_each_tile_has_a_cold_seed():
    rng = np.random.default_rng(42)
    row = rng.normal(size=(1, 1, 256)).astype(np.float32)
    values = np.broadcast_to(row, (2, 128, 256)).copy()
    result = observe(values, tile=32)
    direct, live, _, _ = [case["statistics"] for case in result["cases"]]
    assert direct["rows"] == live["rows"] == 256
    assert direct["dense_vectors"] == 256
    assert live["dense_vectors"] == 8
    assert live["exact_reuse_rows"] == 248
    assert live["array_vectors"] == 256 + 8
