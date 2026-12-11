"""Analytical norm-gate boundaries, price semantics and capsule-layout anchors."""

from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_saved_headroom import open_input
from retirement_headroom import admission_regions, normalized_cost_bounds, service_demand
from saved_headroom_data import Capsule


def test_three_regions_and_exact_nonzero_boundaries():
    # epsilon=1/2, ||y||=4: definite radius<=1, possible radius<=2.
    radii = np.array([1.0, 2.25, 4.0, np.nextafter(4.0, np.inf)])
    actual = admission_regions(radii, np.full(4, 16.0), [0.5])
    np.testing.assert_array_equal(actual, [[2, 1, 1, 0]])


def test_unresolved_region_really_allows_pass_and_fail_directions():
    y, r, epsilon = Fraction(4), Fraction(3, 2), Fraction(1, 2)
    low, high = y - r, y + r
    assert (1 + epsilon) * r > epsilon * abs(low)
    assert (1 + epsilon) * r <= epsilon * abs(high)
    assert abs(low - y) == abs(high - y) == r


def test_zero_reference_is_not_discarded():
    np.testing.assert_array_equal(admission_regions(np.array([0.0, 1.0]),
                                                   np.zeros(2), [0.05]), [[2, 0]])


def test_paid_recomputation_price_and_negative_headroom_are_retained():
    low, high = normalized_cost_bounds(np.array([0, 1, 2]), 0.01, 0.5, 1.0)
    np.testing.assert_allclose(low, [1.49, 0.5, 0.5])
    np.testing.assert_allclose(high, [1.5, 1.5, 0.51])
    assert (1 - high[0]) < 0
    _, expensive = normalized_cost_bounds(np.array([2]), 0.01, 0.5, 1.5)
    assert expensive.item() == pytest.approx(0.515)


def test_joint_served_failure_does_not_imply_conditional_acceptance_risk():
    # y=1, r=epsilon=1/10. The common output z=1 is rejected; a rare
    # z=2, outside the radius event, is accepted and violates fidelity.
    # All accepted outputs are wrong although served failure mass is1/100.
    y, r, epsilon = Fraction(1), Fraction(1, 10), Fraction(1, 10)
    states = ((Fraction(99, 100), Fraction(1)), (Fraction(1, 100), Fraction(2)))
    accepted = failed = Fraction(0)
    for probability, z in states:
        if (1 + epsilon) * r <= epsilon * abs(z):
            accepted += probability
            if abs(z - y) > epsilon * abs(y):
                failed += probability
    assert accepted == failed == Fraction(1, 100)
    assert failed / accepted == 1


def test_native_tail_and_streamed_matrix_retention_counts():
    sana = service_demand(16, 2880, 128)
    assert sana["high_issues"] == 368 and sana["cheap_issues"] == 192
    assert sana["cheap_issues"] / sana["high_issues"] == 12 / 23
    assert sana["fp32_result_bytes"] == 8192
    ltx = service_demand(128, 16384, 128)
    assert ltx["high_issues"] == 16384 and ltx["cheap_issues"] == 8192
    assert ltx["original_bf16_source_bytes"] == 4 * 1024**2
    assert ltx["fp32_result_bytes"] == 64 * 1024
    assert ltx["cohort_norm_additions"] == 16383


@pytest.mark.parametrize("risk", [0, 1, -0.5])
def test_invalid_risk_rejects(risk):
    with pytest.raises(ValueError, match="Risk"):
        normalized_cost_bounds(np.array([2]), risk, 0.5, 1.0)


@pytest.mark.parametrize("prefix", ["results/original", ""])
def test_both_existing_capsule_layouts_verify_before_case_access(tmp_path, prefix):
    base = prefix + "/" if prefix else ""
    payload = b"owned statistic bytes"
    record = dict(statistics="case.bin", statistics_sha256=sha256(payload).hexdigest())
    report = json.dumps(dict(status="complete", cases=[record] * 20)).encode()
    members = {base + "report.json": report, base + "case.bin": payload}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    raw = output.getvalue()
    manifest = dict(capsule_sha256=sha256(raw).hexdigest(),
                    members={name: sha256(value).hexdigest() for name, value in members.items()})
    if prefix:
        manifest["result_directory"] = prefix
    (tmp_path / "evidence.zip").write_bytes(raw)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with Capsule(tmp_path) as capsule:
        assert capsule.statistics_bytes(capsule.report["cases"][0]) == payload
    independent, actual_prefix, actual, _, _ = open_input(tmp_path)
    try:
        assert actual_prefix == base and actual["cases"][0] == record
    finally:
        independent.close()
