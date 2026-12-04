"""Manual operator and MAC-denominator controls for the pinned-profile screen."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_winograd_axis_costs import analyze_profile


def profile():
    call = dict(
        dimensions=3,
        kernel=[3] * 3,
        stride=[1] * 3,
        dilation=[1] * 3,
        groups=1,
        output_shape=[1, 128, 2, 2, 2],
        input_shape=[1, 96, 4, 4, 4],
        channels=96,
        outputs=128,
        macs=8 * 128 * 96 * 27,
        name="c96",
    )
    return dict(
        model="manual", scope="shape-only", geometry=dict(convolution_calls=[call])
    )


def test_one_axis_beats_the_direct_spatial_full_baseline_on_tied_rows():
    result = analyze_profile(profile())
    case = result["operators"][0]["cases"][1]
    chosen = case["row_primary_all_axis_choice"]
    baseline = case["row_primary_direct_spatial_full_choice"]
    assert chosen["transformed_dimensions"] == 1
    assert baseline["transformed_dimensions"] == 2
    assert chosen["core_partial_vectors"] == baseline["core_partial_vectors"] == 64
    assert chosen["external_partial_then_inverse_vector_additions"] == 64
    assert baseline["external_partial_then_inverse_vector_additions"] == 80
    assert (
        sum(result["summary"][1]["all_axis_selected_dimension_macs"].values())
        == 8 * 128 * 96 * 27
    )


def test_bad_source_mac_count_is_not_silently_trusted():
    document = profile()
    document["geometry"]["convolution_calls"][0]["macs"] += 1
    with pytest.raises(ValueError, match="MAC"):
        analyze_profile(document)
