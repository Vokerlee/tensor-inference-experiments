from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_projection_work import WorkLedger, policies
from post_affine_control import AffineEncoding, encode as encode8
from unsigned_affine9 import encode as encode9


def test_sparse_and_complemented_high_costs_are_separate_from_array_vectors():
    codes = np.full((1, 6, 256), 10, np.int32)
    codes[0, 0, :2] += 256
    codes[0, 1] = codes[0, 0] + 1
    codes[0, 2] += 256
    codes[0, 2, :3] -= 256
    codes[0, 3] = codes[0, 2] + 1
    codes[0, 4] = 0
    codes[0, 5] = codes[0, 3] + 1
    source = AffineEncoding(
        codes,
        np.ones((1, 6), np.float32),
        None,
        np.zeros((1, 6), np.int16),
        "zero-point9-unsigned",
    )
    histogram, rows = policies(source)
    assert histogram["zero_source_rows"] == 1
    direct = next(
        r
        for r in rows
        if r["limit"] == 4 and not r["reuse"] and r["low_format"] == "unsigned"
    )["counts"]
    reused = next(
        r
        for r in rows
        if r["limit"] == 4 and r["reuse"] and r["low_format"] == "unsigned"
    )["counts"]
    dense = next(
        r
        for r in rows
        if r["limit"] == 0 and not r["reuse"] and r["low_format"] == "unsigned"
    )["counts"]
    assert dense["high_array_vectors"] == 5
    assert direct["high_array_vectors"] == reused["high_array_vectors"] == 0
    assert direct["sparse_weight_row_updates"] == 13
    assert reused["sparse_weight_row_updates"] == 5
    assert reused["exact_high_repeat_rows"] == 3
    assert direct["low_array_vectors"] == 5


def test_zero_rows_bypass_both_low_contracts_and_observation_is_not_N_replayed():
    source = encode9(np.zeros((1, 128, 256), np.float32))
    ledger = WorkLedger(4096)
    ledger.observe(source, 0)
    report = ledger.report()
    for row in report["alternatives"]:
        assert row["source_counts"]["low_array_vectors"] == 0
        assert row["source_counts"]["potential_offset_vectors"] == 0
        assert row["projected_work"]["zero_source_rows"] == 128 * 32
    assert report["coordinates"]["0"]["code_payload_bits"] == 128 * 256 * 9
    assert report["coordinates"]["0"]["source_groups"] == 1


def test_unsigned_and_signed_contracts_are_explicit_and_eight_has_no_high():
    source = encode8(np.full((1, 8, 256), -2, np.float32), mode="zero-point8")
    _, rows = policies(source)
    unsigned = next(
        r
        for r in rows
        if r["limit"] == 0 and not r["reuse"] and r["low_format"] == "unsigned"
    )["counts"]
    signed = next(
        r
        for r in rows
        if r["limit"] == 0 and not r["reuse"] and r["low_format"] == "signed-shifted"
    )["counts"]
    assert unsigned["low_array_vectors"] == 0
    assert signed["low_array_vectors"] == 8
    assert unsigned["potential_offset_vectors"] == 8
    assert all(
        r["counts"]["high_array_vectors"] == 0
        and r["counts"]["sparse_weight_row_updates"] == 0
        for r in rows
    )
    with pytest.raises(ValueError, match="N128"):
        WorkLedger(127)
