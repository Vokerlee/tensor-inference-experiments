"""Numerically equal signed zeros are not a bit-identical path witness."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_temporal_paths import exact_contrast, policy_key


def test_exact_path_comparison_rejects_signed_zero_and_suffix_changes():
    first = {"raw": np.zeros((1, 3), dtype=np.float32), "images": np.zeros((1, 3), dtype=np.float32)}
    second = {key: value.copy() for key, value in first.items()}
    second["raw"][0, -1] = -0.0
    assert np.array_equal(first["raw"], second["raw"])
    with pytest.raises(ValueError, match="output changed"):
        exact_contrast(first, second, campaign="one", reference="two", case="A8", purpose="selected-direct")
    second["raw"][0, -1] = 1
    with pytest.raises(ValueError, match="output changed"):
        exact_contrast(first, second, campaign="one", reference="two", case="A8", purpose="selected-direct")


def test_precision_and_source_formats_are_distinct_policy_keys():
    report = {"settings": {"force_direct": False, "source_codec": "continuation9", "header_source_spread": 1}}
    key = policy_key(report, {"case": "header1-w7"})
    assert key == policy_key({"settings": {**report["settings"], "force_direct": True}}, {"case": "header1-w7"})
    assert key != policy_key({"settings": {**report["settings"], "source_codec": "cells8"}}, {"case": "header1-w7"})
