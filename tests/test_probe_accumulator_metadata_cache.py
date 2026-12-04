"""Closed forms, true metadata contents and owner-switch/locality controls."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_accumulator_metadata_cache import replay


def test_all_declared_cache_scenarios_preserve_records_and_expected_counts():
    words = np.full((4, 32), 3, dtype=np.uint8)
    words[2, ::3] = 4
    exponents = np.arange(4 * 4 * 32, dtype=np.int16).reshape(4, 4, 32)
    configurations = [
        (1, "sequential", 1, False, 1, 0),
        (1, "sequential", 1, True, 4, 3),
        (8, "sequential", 1, False, 32, 24),
        (8, "interleaved", 1, False, 1024, 768),
        (8, "interleaved", 8, False, 8, 0),
    ]
    for repetitions, order, lines, flush, reads, writes in configurations:
        counts, transfers = replay(
            words,
            exponents,
            repetitions=repetitions,
            order=order,
            lines=lines,
            flush=flush,
        )
        assert counts["read_transactions"] == reads
        assert counts["write_transactions"] == writes
        assert counts["verified_previous_control_reads"] == 3 * 32 * repetitions
        assert counts["transfer_bytes"] == len(transfers) * 512
