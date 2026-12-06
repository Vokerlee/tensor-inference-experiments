from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_raw_winograd_frontends import G, encode8, frontend, receiver
from array_evidence_audit import round_bf16
from raw_winograd_frontends import MODES, encode_source, transform
from raw_winograd_receiver import evaluate
from winograd_precision_control import coefficients


def test_independent_bf16_frontends_cover_both_axis_orders_and_rematerialization():
    values = round_bf16(
        np.random.default_rng(42).normal(size=(2, 13, 6, 6)).astype(np.float32)
    )
    for mode in MODES:
        expected = transform(values, mode).values
        assert frontend(values, mode).flags.c_contiguous
        np.testing.assert_array_equal(
            frontend(values, mode).view(np.uint32), expected.view(np.uint32)
        )


def test_independent_encoder_preserves_zero_rows_and_reciprocal_halfway_witness():
    values = (
        np.array([1065616038, 1059134832], np.uint32).view(np.float32).reshape(1, 1, 2)
    )
    values = np.concatenate((values, np.zeros_like(values)), axis=1)
    for reciprocal in (False, True):
        codes, steps = encode8(values, reciprocal)
        expected, _ = encode_source(values, reciprocal=reciprocal)
        np.testing.assert_array_equal(codes, expected.codes)
        np.testing.assert_array_equal(steps, expected.steps)
    assert encode8(values)[0][0, 0, 1] == 78
    assert encode8(values, True)[0][0, 0, 1] == 77


def test_dense_legacy_keeps_signed_zero_semantics_separate_from_sparse_add_graph():
    values = np.full((1, 1, 6, 6), np.float32(-0.0))
    values[:, :, 2, :] = np.float32(0.0)
    for mode in MODES:
        np.testing.assert_array_equal(
            frontend(values, mode).view(np.uint32),
            transform(values, mode).values.view(np.uint32),
        )


def test_independent_receiver_matches_integer_hashes_and_both_inverse_word_orders():
    rng = np.random.default_rng(5)
    for channels in (7, 257):
        patches = round_bf16(rng.normal(size=(1, channels, 6, 6)).astype(np.float32))
        weight = round_bf16(rng.normal(size=(3, channels, 3, 3)).astype(np.float32))
        bias = round_bf16(rng.normal(size=3).astype(np.float32))
        source, kernel = coefficients(patches, weight)
        independent_weight = (
            (G @ weight @ G.T).transpose(2, 3, 1, 0).reshape(16, channels, 3)
        )
        np.testing.assert_array_equal(
            kernel.view(np.uint32), independent_weight.view(np.uint32)
        )
        for reciprocal in (False, True):
            expected, groups, _ = evaluate(source, kernel, bias, reciprocal=reciprocal)
            actual, checked = receiver(
                source, independent_weight, groups, bias, reciprocal
            )
            assert checked == 16 * 4 * 3 * ((channels + 255) // 256)
            for name in actual:
                np.testing.assert_array_equal(
                    actual[name].view(np.uint32), expected[name].view(np.uint32)
                )
