"""Independent identities and metrics reject damaged family evidence."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_winograd_families import audit_operator, verify_identity, product_planes


def direct_flat_metadata():
    # Independent spatial-correlation descriptor: one product per output/tap.
    source, kernel, output = [], [], []
    for y in range(4):
        for x in range(4):
            for r in range(3):
                for s in range(3):
                    b, g, a = [0] * 36, [0] * 9, [0] * 16
                    b[(y + r) * 6 + x + s] = 1
                    g[r * 3 + s] = 1
                    a[y * 4 + x] = 1
                    source.append(b)
                    kernel.append(g)
                    output.append(a)
    return {
        "forms": {"source": source, "kernel": kernel, "output": output},
        "real_products": 144,
        "source_extent": 6,
        "output_tile": 4,
        "output_denominator": 1,
        "nonzero_coefficients": dict.fromkeys(("source", "kernel", "output"), 144),
    }


def test_flat_identity_is_independent_of_separability_and_product_count():
    metadata = direct_flat_metadata()
    assert verify_identity(metadata) == 5184
    assert product_planes(metadata) == 144


@pytest.mark.parametrize(
    "damage", ["coefficient", "denominator", "boolean", "planes", "missing"]
)
def test_flat_recorded_coefficient_corruption_is_rejected(damage):
    metadata = direct_flat_metadata()
    if damage == "coefficient":
        metadata["forms"]["source"][0][0] = -1
    elif damage == "denominator":
        metadata["output_denominator"] = 2
    elif damage == "boolean":
        metadata["forms"]["kernel"][0][0] = True
    elif damage == "planes":
        metadata["real_products"] = 145
    else:
        del metadata["forms"]
    with pytest.raises(ValueError):
        verify_identity(metadata)


def standard_metadata():
    # Published standard F4 coefficients, without importing their constructor.
    matrices = {
        "input": [
            [4, 0, -5, 0, 1, 0],
            [0, -4, -4, 1, 1, 0],
            [0, 4, -4, -1, 1, 0],
            [0, -2, -1, 2, 1, 0],
            [0, 2, -1, -2, 1, 0],
            [0, 4, 0, -5, 0, 1],
        ],
        "weight": [
            ["1/4", 0, 0],
            ["-1/6", "-1/6", "-1/6"],
            ["-1/6", "1/6", "-1/6"],
            ["1/24", "1/12", "1/6"],
            ["1/24", "-1/12", "1/6"],
            [0, 0, 1],
        ],
        "output": [
            [1, 1, 1, 1, 1, 0],
            [0, 1, -1, 2, -2, 0],
            [0, 1, 1, 4, 4, 0],
            [0, 1, -1, 8, -8, 1],
        ],
    }
    return {
        "stages": {name: {"coefficients": value} for name, value in matrices.items()}
    }


def test_exact_metadata_identity_rejects_inverse_change():
    metadata = standard_metadata()
    verify_identity(metadata)
    metadata["stages"]["output"]["coefficients"][2][1] = "1099511627777/1099511627776"
    with pytest.raises(ValueError):
        verify_identity(metadata)


def test_independent_identity_check_supports_nonminimal_product_rank():
    metadata = standard_metadata()
    metadata["stages"]["input"]["coefficients"].append([0] * 6)
    metadata["stages"]["weight"]["coefficients"].append([0] * 3)
    for row in metadata["stages"]["output"]["coefficients"]:
        row.append(0)
    assert verify_identity(metadata) == 72


def fixture():
    operator = {
        "layer": "fixture",
        "patch_shape": [2, 256, 6, 6],
        "output_shape": [1, 1, 8, 8],
        "shape_only_bf16_f4_preferred_to_int8_f2": False,
    }
    source = {
        "patches": np.zeros((2, 256, 6, 6)),
        "reference_fp64": np.zeros((2, 1, 4, 4)),
        "f2-linear-error_squared": np.array([16.0, 16.0]),
    }
    arrays, rows = {}, []
    for format in ("bf16", "pot", "linear"):
        source[f"f4-{format}-output"] = np.ones((2, 1, 4, 4))
        name = "standard-" + format
        arrays[name + "-output"] = np.ones((2, 1, 4, 4))
        arrays[name + "-error_squared"] = np.array([16.0, 16.0])
        source["f4-" + format + "-output"] = np.ones((2, 1, 4, 4))
        bf16 = format == "bf16"
        rows.append(
            {
                "family": "standard",
                "format": format,
                "operator": 0,
                "layer": "fixture",
                "sample_regions": 2,
                "baseline": "f2-linear",
                "baseline_vectors_per_region": 64,
                "candidate_vectors_per_region": 72 if bf16 else 36,
                "same_sse_oracle_regions": 0 if bf16 else 2,
                "same_sse_oracle_saved_vectors": 0 if bf16 else 56,
                "K": 128 if bf16 else 256,
                "N": 128,
                "input_vectors": 144 if bf16 else 72,
                "weight_payload_bytes": 18432 if bf16 else 9216,
                "weight_scale_bytes": 0 if bf16 else 144,
                "activation_groups": 0 if bf16 else 72,
                "activation_scale_logical_bits": (
                    0 if bf16 else 72 * (16 if format == "pot" else 32)
                ),
                "output_dequant_scalar_multiplications": 0 if bf16 else 144,
                "transformed_source_values": 18432,
                "baseline_sample_sse": 32.0,
                "candidate_sample_sse": 32.0,
            }
        )
    return arrays, source, operator, rows


def test_matching_metrics_retain_oracle_scope_and_stronger_control():
    arrays, source, operator, rows = fixture()
    checked = audit_operator(
        arrays, source, operator, rows, 0, {"standard": standard_metadata()}
    )
    assert [row["saved_vectors"] for row in checked] == [0, 56, 56]


@pytest.mark.parametrize(
    "damage", ["output", "error", "work", "duplicate", "scale-width"]
)
def test_modified_outputs_errors_or_accounting_are_rejected(damage):
    arrays, source, operator, rows = deepcopy(fixture())
    if damage == "output":
        arrays["standard-pot-output"][0, 0, 0, 0] = 2
    elif damage == "error":
        arrays["standard-linear-error_squared"][0] += 1
    elif damage == "work":
        rows[0]["input_vectors"] = 0
    elif damage == "scale-width":
        rows[2]["activation_scale_logical_bits"] //= 2
    else:
        rows[-1] = rows[0]
    with pytest.raises((ValueError, AssertionError, KeyError)):
        audit_operator(
            arrays, source, operator, rows, 0, {"standard": standard_metadata()}
        )
