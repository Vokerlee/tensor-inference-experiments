from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from raw_winograd_frontends import MODES, encode_source, transform
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode


def test_legacy_is_the_historical_transform_and_add_graphs_match_exact_small_inputs():
    values = np.arange(1, 73, dtype=np.float32).reshape(2, 1, 6, 6)
    legacy = subtile_inputs(torch.from_numpy(values), 2).numpy()
    for mode in MODES:
        result = transform(values, mode)
        np.testing.assert_array_equal(result.values, legacy)
        assert result.statistics["source_values_changed"] == 0
    assert (
        transform(values, "fp32-direct").statistics["first_stage_bytes_per_value"] == 0
    )


def test_bf16_staging_changes_some_intermediates_and_rejects_non_bf16_input():
    values = np.random.default_rng(42).normal(size=(2, 7, 6, 6)).astype(np.float32)
    values = torch.from_numpy(values).bfloat16().float().numpy()
    for mode in ("bf16-vertical", "bf16-horizontal", "bf16-both"):
        result = transform(values, mode)
        assert result.statistics["first_stage_bf16_changed_values"] > 0
        assert result.statistics["first_stage_bytes_per_value"] == 2
    values[0, 0, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    with pytest.raises(ValueError):
        transform(values, "legacy")


def test_reciprocal_encoder_has_same_steps_but_can_change_halfway_codes():
    rng = np.random.default_rng(4)
    values = rng.normal(size=(16, 8, 7)).astype(np.float32)
    reference = encode(values, 8)
    division, changes = encode_source(values)
    reciprocal, different = encode_source(values, reciprocal=True)
    np.testing.assert_array_equal(reference.codes, division.codes)
    np.testing.assert_array_equal(reference.steps, reciprocal.steps)
    assert changes == 0 and different == np.count_nonzero(
        reciprocal.codes != division.codes
    )
    zero = np.zeros((16, 1, 1), np.float32)
    assert not encode_source(zero, reciprocal=True)[0].codes.any()
    witness = (
        np.array([1065616038, 1059134832], np.uint32).view(np.float32).reshape(1, 1, 2)
    )
    division, _ = encode_source(witness)
    reciprocal, different = encode_source(witness, reciprocal=True)
    np.testing.assert_array_equal(division.codes, [[[127, 78]]])
    np.testing.assert_array_equal(reciprocal.codes, [[[127, 77]]])
    assert different == 1
