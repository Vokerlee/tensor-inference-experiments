"""Independent whole-region layouts reject integer, scale and retirement damage."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_spatial_digit_quality import audit_arrays
from probe_spatial_affine_winograd import quantize
from probe_spatial_digit_quality import execute_operator
from probe_spatial_winograd_digits import screen_group


def fixture():
    rng = np.random.default_rng(413)
    patches = rng.normal(size=(2, 32, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(5, 32, 3, 3)).astype(np.float32)
    bias = np.arange(5, dtype=np.float32)
    sc, se = quantize(patches, (1, 2, 3), 8)
    wc, we = quantize(weights, (1, 2, 3), 8)
    rows, _ = screen_group(sc, wc)
    for row in rows:
        row.update(
            group=0,
            source_code_identity=array_identity(sc),
            weight_code_identity=array_identity(wc),
            source_exponent_identity=array_identity(se),
            weight_exponent_identity=array_identity(we),
        )
    _, arrays = execute_operator(patches, weights, bias, rows, ["none", "dc", "planes"])
    return patches, weights, bias, arrays


def test_independent_full_region_integer_and_retirement_replay():
    patches, weights, bias, arrays = fixture()
    result = audit_arrays(patches, weights, bias, arrays)
    assert result["integer_group_values_checked"] == 2 * 4 * 5 * 4
    assert result["retired_values_checked"] == 2 * 2 * 5 * 16


@pytest.mark.parametrize(
    "name",
    [
        "integer_group_outputs",
        "source_exponents",
        "weight_exponents",
        "group_retired_fp32",
        "direct_partial_fp32",
    ],
)
def test_each_preserved_contract_rejects_altered_values(name):
    patches, weights, bias, arrays = fixture()
    arrays[name].flat[0] += 1
    with pytest.raises(AssertionError):
        audit_arrays(patches, weights, bias, arrays)
