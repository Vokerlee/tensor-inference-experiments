from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from early_partial_header import encode, predict, prepare_weight_bound
from partial_state_storage import decode


def test_bound_precedes_product_and_covers_independent_dense_recurrence():
    rng = np.random.default_rng(42)
    w = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    scales = np.ldexp(rng.uniform(0.5, 1, 128).astype(np.float32), -11)
    metadata = prepare_weight_bound(w, scales)
    assert metadata.aligned_metadata_bytes == 8
    center = np.array([0, 50, -100, 350], np.int16)
    fine = np.array([False, False, False, True])
    step = np.array([0.03, 0.005, 0.07, 0.01], np.float32)
    old = rng.uniform(-20, 20, (4, 128)).astype(np.float32)
    header = predict(
        source_steps=step, centers=center, refined=fine, weight=metadata, previous=old
    )
    q = rng.integers(-128, 128, (4, 256), dtype=np.int32) + center[:, None]
    q[-1] = rng.integers(-510, 511, 256)
    integer = q.astype(np.int64) @ w.astype(np.int64)
    weighted = (integer.astype(np.float32) * step[:, None]) * scales[None]
    value = old + weighted
    assert np.all(np.abs(value).max(-1) <= header.bound)
    stored = encode(value, header)
    assert stored.metadata_bytes == 8 and np.isfinite(decode(stored)).all()


def test_signed_worst_case_and_zero_group():
    w = np.full((256, 128), -128, np.int8)
    metadata = prepare_weight_bound(w, np.ones(128, np.float32))
    assert metadata.maximum_column_l1 == 32768
    header = predict(
        source_steps=np.ones(1, np.float32),
        centers=np.zeros(1, np.int16),
        refined=np.ones(1, bool),
        weight=metadata,
    )
    value = np.full((1, 128), -16711680, np.float32)
    assert header.bound[0] == 16711680
    assert np.isfinite(decode(encode(value, header))).all()
    zero = prepare_weight_bound(np.zeros_like(w), np.ones(128, np.float32))
    h = predict(
        source_steps=np.ones(1, np.float32),
        centers=np.zeros(1, np.int16),
        refined=np.zeros(1, bool),
        weight=zero,
    )
    assert h.bound[0] == h.exponents[0] == 0


def test_underflow_is_measured_not_hidden_and_bound_violation_rejected():
    w = np.ones((256, 128), np.int8)
    h = predict(
        source_steps=np.ones(1, np.float32),
        centers=np.zeros(1, np.int16),
        refined=np.zeros(1, bool),
        weight=prepare_weight_bound(w, np.ones(128, np.float32)),
    )
    x = np.full((1, 128), np.float32(2**-40), np.float32)
    assert np.count_nonzero(decode(encode(x, h))) == 0
    with pytest.raises(ValueError, match="envelope"):
        encode(np.full((1, 128), h.bound[0] * 2, np.float32), h)


def test_nonfinite_early_bound_is_explicitly_unsupported():
    with pytest.raises(OverflowError, match="bound"):
        predict(
            source_steps=np.full(1, np.finfo(np.float32).max, np.float32),
            centers=np.zeros(1, np.int16),
            refined=np.ones(1, bool),
            weight=prepare_weight_bound(
                np.ones((256, 128), np.int8), np.ones(128, np.float32)
            ),
        )
