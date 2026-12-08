from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_isolated_decoder_work import header_work, dense_base, frontier
from isolated_axis_scatter import IsolatedAxisScatter


def headers():
    rng = np.random.default_rng(72)
    result = []
    for _ in range(2):
        mode = rng.integers(0, 3, (4, 4), dtype=np.uint8)
        outlier = rng.integers(0, 4, (4, 4))
        result.append(
            dict(
                mode=mode.tolist(),
                outlier=outlier.tolist(),
                mode_counts=np.bincount(mode.ravel(), minlength=3).tolist(),
                outlier_counts=np.bincount(outlier.ravel(), minlength=4).tolist(),
            )
        )
    return result


@pytest.mark.parametrize("layout", ["early", "spatial", "vertical"])
def test_header_equations_match_mixed_mode_stream_and_first_negative_assignments(
    layout,
):
    records = headers()
    actual = IsolatedAxisScatter(
        groups=2,
        windows=4,
        outputs=5,
        layout="spatial" if layout == "early" else layout,
    )
    for group, record in enumerate(records):
        mode = np.asarray(record["mode"], np.uint8)
        if layout == "early":
            mode = np.zeros_like(mode)
        actual.begin_group(
            group,
            np.ones((16, 4), np.float32),
            np.ones((16, 5), np.float32),
            mode,
            np.asarray(record["outlier"]),
            np.ones((16, 4), bool),
            np.ones(16, bool),
        )
        for j in range(4):
            for i in range(4):
                for window in range(4):
                    actual.push(group, j, i, window, np.ones(5, np.float32))
    actual.finish()
    measured = actual.report()
    expected = header_work(records, 5, layout)
    assert measured["scalar_scale_multiplies"] == expected["scalar_scale_multiplies"]
    assert (
        measured["inverse_scalar_additions"]
        == (28 * 2 - 4) * 4 * 5 + expected["extra_additions"]
    )
    assert (
        measured["scalar_assignments"]
        == (8 * 2 + 4) * 4 * 5 + expected["extra_assignments"]
    )
    assert measured["leading_scalar_negations"] == expected["leading_scalar_negations"]


@pytest.mark.parametrize("corruption", ["mode", "index", "histogram"])
def test_bad_header_mode_index_or_histogram_is_rejected(corruption):
    record = headers()[0]
    if corruption == "mode":
        record["mode"][0][0] = 3
    elif corruption == "index":
        record["outlier"][0][0] = -1
    else:
        record["mode_counts"][0] += 1
    with pytest.raises(ValueError):
        header_work([record], 128, "spatial")


def test_copy_and_sign_prices_can_change_the_observed_frontier():
    points = [
        dict(
            case="a",
            source="first",
            image_mse=0.01,
            work=dict(
                scalar_scale_multiplies=5,
                inverse_scalar_additions=4,
                scalar_assignments=10,
                leading_scalar_negations=1,
            ),
        ),
        dict(
            case="b",
            source="second",
            image_mse=0.009,
            work=dict(
                scalar_scale_multiplies=8,
                inverse_scalar_additions=2,
                scalar_assignments=1,
                leading_scalar_negations=0,
            ),
        ),
    ]
    assert not frontier(points, metric="image_mse", copy_cost=0, sign_cost=0)[0][
        "dominated_by"
    ]
    for copy, sign in ((1, 0), (0, 1), (1, 1)):
        result = frontier(points, metric="image_mse", copy_cost=copy, sign_cost=sign)
        assert result[0]["dominated_by"] == [dict(case="b", source="second")]
        assert not result[1]["dominated_by"]


@pytest.mark.parametrize("corruption", ["tail", "zero"])
def test_dense_scope_rejects_tail_panels_or_zero_support(corruption):
    record = dict(
        input_shape=[1, 257, 4, 4],
        output_shape=[1, 128, 4, 4],
        work=dict(zero_coordinate_rows=0, zero_weight_coordinate_rows=0),
    )
    assert dense_base(record)["scalar_assignments"] == 10240
    damaged = deepcopy(record)
    if corruption == "tail":
        damaged["output_shape"][1] = 127
    else:
        damaged["work"]["zero_coordinate_rows"] = 1
    with pytest.raises(ValueError):
        dense_base(damaged)
