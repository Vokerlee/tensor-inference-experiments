"""Selection integrity and exact scale boundaries for independent source replay."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_source_scales import scale_for, validate_coverage


def inventory():
    weights = [{"checkpoint_key": f"w{b}", "block": b} for b in range(3)]
    calls = [
        {
            "checkpoint_key": w["checkpoint_key"],
            "block": w["block"],
            "step": t,
            "operation": "projection",
        }
        for w in weights
        for t in (0, 4)
    ]
    capture = {"calls": calls}
    probe = {"weights": weights}
    evidence = {
        "settings": {
            "group": 256,
            "panel": 128,
            "formats": ["pot", "dyadic3", "linear"],
            "blocks": [0, 2],
        },
        "weights": [weights[0], weights[2]],
        "calls": [dict(c) for c in calls if c["block"] in (0, 2)],
    }
    return evidence, capture, probe


def test_selected_blocks_require_every_native_invocation():
    evidence, capture, probe = inventory()
    validate_coverage(evidence, capture, probe)
    evidence["calls"].pop()
    with pytest.raises(ValueError, match="call coverage"):
        validate_coverage(evidence, capture, probe)


@pytest.mark.parametrize(
    "mutation", ["duplicate", "wrong_label", "unknown_block", "missing_weight"]
)
def test_auditor_rejects_misleading_coverage(mutation):
    evidence, capture, probe = deepcopy(inventory())
    if mutation == "duplicate":
        evidence["calls"].append(evidence["calls"][0].copy())
    elif mutation == "wrong_label":
        evidence["calls"][0]["operation"] = "other"
    elif mutation == "unknown_block":
        evidence["settings"]["blocks"] = [0, 7]
    else:
        evidence["weights"].pop()
    with pytest.raises(ValueError):
        validate_coverage(evidence, capture, probe)


@pytest.mark.parametrize("maximum", [0, 1, 127, 128, 255, 0.000123, 32_000])
def test_linear_scale_is_the_smallest_containing_fp32(maximum):
    maximum = np.float32(maximum)
    step = scale_for(maximum, "linear")
    if maximum == 0:
        assert step == 1
    else:
        ratio = Fraction(float(maximum)) / 127
        assert Fraction(float(step)) >= ratio
        assert Fraction(float(np.nextafter(step, np.float32(0)))) < ratio


def test_exact_power_and_dyadic_boundary_are_not_rounded_to_next_bin():
    for fmt in ("pot", "dyadic3", "linear"):
        assert scale_for(np.float32(127), fmt) == 1
    assert scale_for(np.float32(127 * 1.125), "dyadic3") == 1.125
    assert scale_for(np.float32(128), "pot") == 2
    assert scale_for(np.float32(128), "dyadic3") == 1.125


@pytest.mark.parametrize("maximum", [-1, np.inf, np.nan, np.float32(2**-140)])
def test_unsupported_scale_domain_is_refused(maximum):
    with pytest.raises(ValueError):
        scale_for(maximum, "linear")
