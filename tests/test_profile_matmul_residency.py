"""Reject wrong native captures and mismatched full/sample receiver geometry."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_matmul_residency import observed_shapes, require_capture_identity


def fixture():
    capture = dict(
        status="complete",
        calls=[
            dict(
                checkpoint_key="projection.weight",
                step=0,
                input_shape=[2, 7392, 16384],
                output_shape=[2, 7392, 4096],
                arrays_sha256="shape-source",
            )
        ],
    )
    parent = dict(
        status="complete",
        capture_report_sha256="native-large",
        weights=[dict(key="projection.weight", shape_kn=[16384, 4096])],
        calls=[dict(checkpoint_key="projection.weight", step=0, rows=4)],
    )
    return capture, parent


def test_exact_capture_and_weight_shape_relation_required():
    capture, parent = fixture()
    require_capture_identity("native-large", parent)
    assert observed_shapes(capture, parent)[0]["sampled_rows"] == 4
    with pytest.raises(ValueError, match="SHA256"):
        require_capture_identity("different-small-native", parent)
    parent["weights"][0]["shape_kn"] = [4096, 16384]
    with pytest.raises(ValueError, match="disagree"):
        observed_shapes(capture, parent)


def test_capture_duplicate_shape_and_bad_batch_dimensions_reject():
    capture, parent = fixture()
    capture["calls"].append(capture["calls"][0].copy())
    with pytest.raises(ValueError, match="duplicate"):
        observed_shapes(capture, parent)
    capture["calls"].pop()
    capture["calls"][0]["output_shape"][0] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        observed_shapes(capture, parent)
