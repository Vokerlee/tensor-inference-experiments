"""Independent full-model evidence readers reject corrupted provenance."""

import copy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from report_paired_filter_decoder import audit_preparation, decisions


def test_decision_reader_binds_case_call_position_and_file_bytes(tmp_path):
    path = tmp_path / "auto-r1-pot/decisions/call-000002.npz"
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, selected_sfc46=np.array([True]))
    row = {
        "decisions": "auto-r1-pot/decisions/call-000002.npz",
        "decisions_sha256": digest(path),
    }
    assert decisions(tmp_path, "auto-r1-pot", row, 2)["selected_sfc46"][0]
    with pytest.raises(ValueError, match="path"):
        decisions(tmp_path, "auto-r1-pot", row, 3)
    np.savez_compressed(path, selected_sfc46=np.array([False]))
    with pytest.raises(ValueError, match="container changed"):
        decisions(tmp_path, "auto-r1-pot", row, 2)


def preparation():
    case = {"wide_layers": ["conv"], "routed_weight_preparation": []}
    for family, planes in [("f2", 16), ("sfc46", 46)]:
        case["routed_weight_preparation"].append(
            {
                "layer": "conv",
                "family": family,
                "channels": 256,
                "outputs": 129,
                "weight_code_bytes": planes * 256 * 129,
                "weight_scale_bytes": planes * 129 * 4,
                "stored_factor_bytes": planes * 5 * 256 + planes * 10,
                "decoded_factor_bytes": planes * 5 * 256 * 4,
                "weight_codes_sha256": "0" * 64,
                "weight_scales_sha256": "1" * 64,
                "decoded_factor_sha256": {
                    name: "2" * 64
                    for name in ("delta_factor", "source_factor", "residual_factor")
                },
            }
        )
    return case, {"conv": ([1, 256, 7, 9], [1, 129, 7, 9])}


def test_weight_only_preparation_has_complete_independent_byte_geometry():
    case, shapes = preparation()
    audit_preparation(case, shapes, "auto", "pot")
    case["routed_weight_preparation"][0]["weight_code_bytes"] -= 1
    with pytest.raises(ValueError, match="extent"):
        audit_preparation(case, shapes, "auto", "pot")


def test_integer_descriptor_payload_and_arithmetic_are_independently_checked():
    case, shapes = preparation()
    for row in case["routed_weight_preparation"]:
        planes = 16 if row["family"] == "f2" else 46
        row["stored_factor_bytes"] = planes * (256 * 5 + 5)
        row["decoded_factor_bytes"] = row["stored_factor_bytes"]
        row["decoded_factor_sha256"] = {
            key: "2" * 64
            for key in (
                "projection_codes",
                "residual_codes",
                "projection_header",
                "residual_header",
                "residual_shift",
            )
        }
        row["observer_arithmetic"] = {
            "coefficient_bits": 8,
            "component_bits": 12,
            "execution_container": "torch.int64",
            "postscale_dtype": "torch.float32",
            "fractional_bits": 7,
        }
    audit_preparation(case, shapes, "auto", "int8-r12")
    case["routed_weight_preparation"][0]["observer_arithmetic"]["component_bits"] = 16
    with pytest.raises(ValueError, match="arithmetic"):
        audit_preparation(case, shapes, "auto", "int8-r12")


@pytest.mark.parametrize("kind", ["missing", "duplicate", "bad_hash"])
def test_incomplete_or_unbound_preparation_is_rejected(kind):
    case, shapes = preparation()
    if kind == "missing":
        case["routed_weight_preparation"].pop()
    elif kind == "duplicate":
        case["routed_weight_preparation"].append(
            copy.deepcopy(case["routed_weight_preparation"][0])
        )
    else:
        case["routed_weight_preparation"][0]["weight_codes_sha256"] = "no hash"
    with pytest.raises(ValueError):
        audit_preparation(case, shapes, "auto", "pot")


def test_full_auditor_imports_without_torch_or_producer_modules():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import report_paired_filter_decoder; "
        "assert not any(k in sys.modules for k in ('torch','paired_bilinear_runtime','paired_filter_context'))"
    )
    subprocess.run([sys.executable, "-c", code, str(scripts)], check=True)
