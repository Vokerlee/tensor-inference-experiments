from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_adaptive_winograd_headroom import (
    accepts,
    bound_oracle,
    header_oracle,
    transform_and_count,
)
from headroom_window_probe import digit_statistics, source, transformed
from winograd_headroom_policy import certificate, reconcile


def test_independent_header_and_bound_oracles_cover_zero_tail_and_all_modes():
    rng = np.random.default_rng(42)
    patches = (
        torch.from_numpy(rng.normal(size=(1, 257, 6, 6)).astype(np.float32))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )
    patches[:, 128:256] = 0
    _, original, codes, metadata, _ = source(patches)
    alternate = header_oracle(patches)
    for x, y in zip((original, codes, metadata[3], *metadata[:3]), alternate):
        np.testing.assert_array_equal(x, y)
    packet, energy, residual, _ = metadata
    for row, group in np.ndindex(packet.shape[:2]):
        for mode_index, mode in enumerate(("compact", "wide-taps", "exponent-only")):
            for h in range(7):
                result = certificate(
                    packet[row, group],
                    h,
                    mode=mode,
                    taps=(energy[row, group], residual[row, group]),
                )
                oracle = bound_oracle(
                    packet[row, group],
                    energy[row, group],
                    residual[row, group],
                    h,
                    mode_index,
                )
                assert oracle == (
                    result.energy_lower_q32,
                    result.birth_error_upper_q32,
                    result.alignment_error_upper_q32,
                )
                assert accepts(oracle, 25) == result.accepts(1, 25)


def test_independent_transform_and_repeated_divisibility_count_match():
    rng = np.random.default_rng(123)
    codes = rng.integers(-127, 128, size=(2, 2, 32, 128), dtype=np.int8)
    exponent = rng.integers(-8, 9, size=(2, 2, 32), dtype=np.int32)
    for h in range(7):
        aligned, e = reconcile(codes, exponent, h)
        transformed_codes, _ = transformed(aligned, e)
        expected = digit_statistics(transformed_codes)
        actual = transform_and_count(aligned)
        for x, y in zip(
            actual,
            (
                expected["digit_vectors"],
                expected["high_nonzeros"],
                expected["high_maximum"],
            ),
        ):
            np.testing.assert_array_equal(x, y)
