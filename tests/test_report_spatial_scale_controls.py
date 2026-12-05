"""Weighted error pooling and no-offset mask selection affect conclusions."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_spatial_scale_controls import pooled, work_fields


def test_pooled_error_is_not_the_mean_of_layer_relative_errors():
    actual = pooled(
        [
            dict(sum_squared_error=1.0, reference_squared_energy=1.0),
            dict(sum_squared_error=1.0, reference_squared_energy=99.0),
        ]
    )
    assert actual["relative_l2"] == np.sqrt(0.02)
    assert actual["relative_l2"] != (1 + np.sqrt(1 / 99)) / 2


def test_old_pot_work_is_not_reported_as_zero_or_counted_again_for_other_modes():
    operator = dict(
        execution=[
            dict(
                group=0,
                source_mode="none",
                direct_vectors=20,
                issued_vectors=16,
                saved_vectors=4,
                source_code_identity="source",
                weight_code_identity="weight",
            ),
            dict(
                group=0,
                source_mode="dc",
                direct_vectors=20,
                issued_vectors=0,
                saved_vectors=20,
            ),
        ]
    )
    old = dict(
        rows=[
            dict(
                group=0,
                factored_endpoints=True,
                source_mode="none",
                weight_mode="none",
                source_code_identity="source",
                weight_code_identity="weight",
                all_prepared_nonzero_weight_digit_bank_payload_bytes=32768,
            )
        ]
    )
    result = work_fields(operator, old)
    assert (
        result["issued_vectors"] == 16
        and result["prepared_digit_bank_bytes"] == 32768
        and result["saved_vectors"] == 4
    )
