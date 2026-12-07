from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from high_fifo_reference import plan
from post_affine_control import AffineEncoding
from tagged_high_stream import Contract, schedule
from tagged_stream_values import replay


def inputs():
    rng = np.random.default_rng(679)
    codes = rng.integers(0, 512, (1, 16, 256), dtype=np.int32)
    # Repeats retain HIGH but change LOW, source scales and centers. Effective
    # zero rows must not clear the prior H. Tail-compensated negative seeds
    # and opposite polarities also occur in the same context.
    codes[:, 1::2] = codes[:, ::2] ^ 7
    codes[:, 2] &= 255
    codes[:, 3] = codes[:, 1] ^ 2
    codes[:, 4:6] = 400
    codes[:, 4:6, :2] = 50
    codes[:, 6] = 400
    codes[:, 7] = codes[:, 5] ^ 3
    source = AffineEncoding(
        codes,
        np.linspace(0.001, 0.1, 16, dtype=np.float32)[None],
        None,
        np.arange(-140, -124, dtype=np.int16)[None],
        "zero-point9-unsigned",
    )
    weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    scales = np.linspace(0.01, 0.11, 128, dtype=np.float32)
    old = rng.standard_normal((16, 128)).astype(np.float32)
    return source, weights, scales, old


@pytest.mark.parametrize("port", ("1rw", "1r1w"))
@pytest.mark.parametrize("previous", (False, True))
def test_early_high_overwrite_keeps_row_specific_exact_integer_and_fp32_values(
    port, previous
):
    source, weights, scales, old = inputs()
    refs = tuple(map(int, plan((source.codes[0] >> 8).astype(np.uint8)).references))
    oracle = (
        source.codes[0].astype(np.int64) + source.centers[0, :, None]
    ) @ weights.astype(np.int64)
    contribution = np.multiply(
        oracle.astype(np.float32), source.steps[0, :, None], dtype=np.float32
    )
    contribution = np.multiply(contribution, scales, dtype=np.float32)
    expected = np.add(
        old if previous else np.zeros_like(old), contribution, dtype=np.float32
    )
    for reuse in (False, True):
        for delay in (1, 2, 7):
            stream = schedule(
                refs,
                Contract(1, 3, 1, delay, port, previous),
                reuse=reuse,
            )
            result = replay(source, weights, scales, old if previous else None, stream)
            np.testing.assert_array_equal(result.integer, oracle)
            np.testing.assert_array_equal(
                result.output.view(np.uint32), expected.view(np.uint32)
            )
            assert result.high_products == stream.summary["high_array_packets"]
            assert result.low_products == 16
            if delay == 7:
                assert result.peak_pending_rows > 1


def test_contract_and_source_signature_mismatches_are_rejected():
    source, weights, scales, old = inputs()
    stream = schedule(tuple(range(16)), Contract(previous_partial=False))
    with pytest.raises(ValueError, match="actual source decisions"):
        replay(source, weights, scales, None, stream)
    with pytest.raises(ValueError, match="FP32 partial"):
        replay(source, weights, scales, old, stream)
