"""Static all-panel admission, coordinate ownership and source-support rejection."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from complex_winograd import ORBITS
from packed_complex_contexts import project


def fixture(*, zero_last_panel=False):
    orbits = []
    for i, j, pair in ORBITS:
        support = (
            [[True, False, True]]
            if pair == (i, j)
            else [[True, False, True], [True, False, False], [True, False, True]]
        )
        orbits.append(dict(coordinate=[i, j], code_support=support))
    panels = []
    for panel in (0, 128):
        weights = [
            dict(
                coordinate=o["coordinate"],
                weight_support=[True] * len(o["code_support"]),
            )
            for o in orbits
        ]
        if zero_last_panel and panel == 128:
            next(w for w in weights if len(w["weight_support"]) == 3)["weight_support"][
                2
            ] = False
        panels.append(dict(panel_start=panel, orbits=weights))
    record = dict(
        layer="x",
        batch_start=0,
        groups=[
            dict(
                channel_start=0,
                source_identity=dict(shape=[6, 6, 3, 128]),
                orbits=orbits,
                panels=panels,
            )
        ],
    )
    calls = dict(x=dict(input_shape=[1, 128, 4, 12], output_shape=[1, 129, 4, 12]))
    return [record], calls


def test_union_source_shared_by_two_contexts_preserves_old_semantic_orders():
    records, calls = fixture()
    modes, banks = project(records, calls)
    assert len(modes["x"].selected) == 10 and modes["x"].all_complex
    assert len(banks["x"]) == 2 * (16 + 20)
    assert sum(c.region_rows.sum() for c in banks["x"]) == 2 * (16 * 2 + 10 * 4)
    packed = [c for c in banks["x"] if c.valid_k == 256]
    assert len(packed) == 40
    for context in packed:
        np.testing.assert_array_equal(context.region_rows, [1, 0, 1])
    assert {c.valid_n for c in banks["x"]} == {1, 128}
    assert all(not c.region_rows.flags.writeable for c in banks["x"])


def test_one_inactive_prepared_form_disables_that_source_orbit_for_every_panel():
    records, calls = fixture(zero_last_panel=True)
    modes, banks = project(records, calls)
    assert len(modes["x"].selected) == 9
    assert len(banks["x"]) == 2 * (16 + 18 + 3)


def test_malformed_coherent_source_support_cannot_fake_packing_savings():
    records, calls = fixture()
    orbit = next(
        o for o in records[0]["groups"][0]["orbits"] if len(o["code_support"]) == 3
    )
    orbit["code_support"] = [
        [True, False, True],
        [False, False, False],
        [False, False, True],
    ]
    with pytest.raises(ValueError, match="support contradicts"):
        project(records, calls)
