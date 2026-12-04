"""Independent byte interpretation and baseline cost controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_exponent_storage import GROUPS, encode
from probe_ltx_storage_baselines import reference_words, storage_counts


@pytest.mark.parametrize("group", GROUPS)
def test_native_bits_counts_and_independent_byte_reader(group):
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 0x7F80, (4, 512), dtype=np.uint16)
    raw |= rng.integers(0, 2, raw.shape, dtype=np.uint16) << 15
    raw[:, 0] = 0x8000
    raw[:, 1] = 0
    native = (raw.astype(np.uint32) << 16).view(np.float32)
    packed = encode(native, group=group)
    assert reference_words(packed).tobytes() == raw.tobytes()
    direct = storage_counts(raw, group)
    assert direct["exponent_bytes"] == packed.payload_bytes
    assert direct["exponent_tail_values"] == len(packed.tails)
    tags = (direct["cells"] + 7) // 8
    assert (
        direct["mixed_rank_exponent_oracle_bytes"]
        <= min(direct["rank_bytes"], direct["exponent_bytes"]) + tags
    )


def test_rank_and_exponent_escape_policies_have_different_thresholds():
    raw = np.zeros((1, 32), dtype=np.uint16)
    raw[0, :4] = [127 << 7, 114 << 7, 113 << 7, 0x8000]
    counts = storage_counts(raw, 32)
    assert counts["rank_tail_values"] == 3
    assert counts["exponent_tail_values"] == 1
    assert counts["rank_bytes"] == 44 + 2 + 8 + 6
    assert counts["exponent_bytes"] == 48 + 2 + 8 + 1
