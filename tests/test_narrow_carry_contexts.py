from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_ltx_contexts_share_weights_only_along_token_axis():
    from probe_narrow_carry_cache import contexts

    high = np.zeros((4, 3, 8), np.int8)
    for token in range(4):
        for group in range(3):
            high[token, group, group] = 1 if token % 2 else -1
    streams = contexts(high, "ltx-denoiser-projection")
    assert len(streams) == 3
    for group, stream in enumerate(streams):
        assert stream.shape == (4, 8)
        assert np.all(np.flatnonzero(np.any(stream != 0, axis=0)) == group)
    with pytest.raises(ValueError):
        contexts(high, "unknown")
