"""Complete-control comparison must bind provenance and the input prefix."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_pilot import digest
from sana_paired_observer_decoder import (
    CASES,
    compare_fixed,
    selected_cases,
    validate_controls,
)


def test_select_formats_preserves_defaults_and_explicit_integer_controls():
    assert selected_cases(["dyadic3", "pot"]) == CASES
    assert selected_cases(["int8-r12"])[-1] == ("auto-r1-int8-r12", "auto", "int8-r12")
    for formats in ([], ["unknown"], ["int8-r12", "int8-r12"]):
        with pytest.raises(ValueError):
            selected_cases(formats)


def records():
    fixed = {
        "status": "complete",
        "settings": {"count": 4},
        "checkpoint": {"revision": "pinned"},
        "engine": {"commit": "strict", "dirty": False},
        "product_library_sha256": "library",
        "input_sha256": "inputs",
        "input_manifest_sha256": "manifest",
        "cases": [
            {"case": name}
            for name in ("original", "mixed-linear-f2", "mixed-linear-sfc4-46")
        ],
    }
    current = copy.deepcopy(fixed)
    current["settings"]["count"] = 1
    return fixed, current


def test_smaller_input_prefix_can_compare_with_complete_old_controls():
    validate_controls(*records())


@pytest.mark.parametrize(
    "field",
    [
        "checkpoint",
        "engine",
        "product_library_sha256",
        "input_sha256",
        "input_manifest_sha256",
    ],
)
def test_mismatched_execution_provenance_is_rejected(field):
    fixed, current = records()
    current[field] = "different"
    with pytest.raises(ValueError, match=field):
        validate_controls(fixed, current)


def test_comparison_checks_actual_arrays_and_prefix_instead_of_trusting_psnr(tmp_path):
    directory = tmp_path / "old-run"
    directory.mkdir()
    raw = np.ones((4, 3, 2, 2), dtype=np.float32)
    images = np.ones((4, 3, 2, 2), dtype=np.uint8)
    baseline = directory / "arrays.npz"
    np.savez_compressed(baseline, raw=raw, images=images)
    actual = tmp_path / "current.npz"
    np.savez_compressed(actual, raw=raw[:1], images=images[:1])
    fixed = {
        "cases": [
            {
                "case": "mixed-linear-f2",
                "arrays": "results/old-run/arrays.npz",
                "arrays_sha256": digest(baseline),
            }
        ]
    }
    report = {
        "settings": {"count": 1},
        "cases": [{"case": "fixed-f2", "arrays": str(actual)}],
    }
    checked = compare_fixed(fixed, directory, report)
    assert checked[0]["raw_byte_identical"] and checked[0]["image_byte_identical"]
    np.savez_compressed(actual, raw=raw[:1] * 2, images=images[:1])
    assert not compare_fixed(fixed, directory, report)[0]["raw_byte_identical"]
    np.savez_compressed(baseline, raw=raw * 2, images=images)
    with pytest.raises(ValueError, match="container changed"):
        compare_fixed(fixed, directory, report)


def test_frozen_reference_flag_requires_both_matched_controls(monkeypatch, capsys):
    import sana_paired_observer_decoder as cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sana_paired_observer_decoder.py",
            "--inputs",
            "unused",
            "--engine-library",
            "unused",
            "--fixed-controls",
            "unused",
            "--output",
            "unused",
            "--frozen-reference-control",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "requires --stream-shared-inverse-control" in capsys.readouterr().err
