from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import round_bf16
from compact_f2_source_cache import SourceCache
from compact_range_carry_source import PacketRows, prepare
from probe_streaming_f2_receiver import receive


@pytest.mark.parametrize("inverse", ["early", "late"])
def test_packet_receiving_and_readonly_offline_intermediates(inverse):
    rng = np.random.default_rng(42)
    x = round_bf16(rng.normal(size=(1, 256, 6, 6)).astype(np.float32))
    x[0, 0, 1, 1] = 60
    cache = prepare(x, im2col_reserve_bytes=0)
    codes = np.empty((16, 4, 256), np.int32)
    for p in range(16):
        for u in range(4):
            cache.decode(p, u, 0, codes[p, u])
    oracle = SourceCache(codes, cache.steps, cache.centers, cache.reservation)
    w = rng.integers(-127, 128, size=(16, 256, 256), dtype=np.int8)
    scales = np.full((1, 16, 256), np.float32(0.01))
    expected, work, panels = receive(oracle, w, scales, None, row_mode=inverse)
    reader = PacketRows(cache, inverse=inverse, panels=2)
    calls = []

    def observe(p, g, u, n, integer, scaled):
        assert not integer.flags.writeable and not scaled.flags.writeable
        reference = (codes[p, u].astype(np.int64) + cache.centers[g, p, u]) @ w[
            p, :, n : n + 128
        ].astype(np.int64)
        np.testing.assert_array_equal(integer, reference)
        np.testing.assert_array_equal(
            scaled, integer.astype(np.float32) * cache.steps[g, p, u]
        )
        calls.append((p, g, u, n))

    actual, new_work, new_panels = receive(
        oracle,
        w,
        scales,
        None,
        row_mode=inverse,
        current_source=reader,
        observe_partial=observe,
    )
    record = reader.finish()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert work == new_work and panels == new_panels and len(calls) == 16 * 4 * 2
    assert record["packet_read_bytes"] == 2 * (
        16 * 4 * 263 + 2 * int(cache.counts.sum())
    )
    with pytest.raises(ValueError):
        reader.finish()
