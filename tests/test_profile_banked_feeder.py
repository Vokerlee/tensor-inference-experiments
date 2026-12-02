"""Geometry denominator and output-panel controls for the bank model."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_banked_feeder import profile_rows, summarize


def test_profile_keeps_unsupported_rows_and_distinct_panel_assumptions(tmp_path):
    source = tmp_path / "profile.json"
    base = dict(
        name="conv",
        dimensions=2,
        channels=32,
        outputs=256,
        groups=1,
        kernel=[3, 3],
        dilation=[1, 1],
        input_shape=[1, 32, 8, 8],
        output_shape=[1, 256, 8, 8],
        macs=64 * 256 * 32 * 9,
    )
    grouped = {**base, "name": "depthwise", "groups": 32, "macs": 1000}
    source.write_text(
        json.dumps(
            dict(model="synthetic", geometry=dict(convolution_calls=[base, grouped]))
        )
    )
    metadata, rows = profile_rows(source)
    assert metadata["file"] == source.name and len(metadata["sha256"]) == 64
    assert len(rows) == 12 and sum(r["supported"] for r in rows) == 6
    case = next(r for r in summarize(rows) if r["banks"] == 128 and r["packing"] == 2)
    assert case["total_calls"] == 2 and case["supported_calls"] == 1
    assert case["convolution_macs"] == base["macs"] + 1000
    assert case["affected_mac_fraction"] == base["macs"] / (base["macs"] + 1000)
    assert case["linear"]["full_window_phases"] == 64 * 3
    assert case["kernel-skew"]["full_window_phases"] == 64 * 2
    assert case["linear"]["per_output_panel_phases"] == 2 * 64 * 3
