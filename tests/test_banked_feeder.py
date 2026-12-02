"""Concrete address and scheduling witnesses for the conditional SRAM model."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from banked_feeder import FeederGeometry, read_phase_counts, reordered_schedule


def test_padding_and_bank_rotation_preserve_a_source_slab():
    for channels, banks, layout in product(
        [3, 16, 24, 48, 64, 128, 192],
        [128, 256],
        ["linear", "fixed-skew", "kernel-skew"],
    ):
        geometry = FeederGeometry(channels, 9, 4, banks=banks, kernel=(3, 3, 3))
        addresses = [
            geometry.address(z, y, x, c, layout=layout)
            for z in range(2)
            for y in range(4)
            for x in range(9)
            for c in range(channels)
        ]
        assert len(set(addresses)) == len(addresses)
        assert max(row for _, row in addresses) < 2 * 4 * geometry.row_words // banks


def test_balanced_reordering_reaches_the_lower_bound_without_lost_words():
    cases = [
        (32, (1, 3, 3)),
        (16, (1, 3, 3)),
        (48, (3, 3, 3)),
        (64, (3, 3, 3)),
        (128, (3, 3, 3)),
        (24, (1, 5, 5)),
    ]
    for (channels, kernel), banks, bus_words, layout in product(
        cases, [128, 256], [64, 128, 192], ["linear", "fixed-skew", "kernel-skew"]
    ):
        geometry = FeederGeometry(
            channels, 16, 16, banks=banks, bus_words=bus_words, kernel=kernel
        )
        requests = geometry.requests(layout=layout, origin=(1, 2, 3))
        counts = read_phase_counts(requests, banks=banks, bus_words=bus_words)
        schedule = reordered_schedule(requests, banks=banks, bus_words=bus_words)
        assert len(schedule) == counts["reordered"] <= counts["fixed_chunks"]
        assert sorted(i for cycle in schedule for i, _, _ in cycle) == list(
            range(len(requests))
        )
        for cycle in schedule:
            assert len(cycle) <= bus_words
            assert len({b for _, b, _ in cycle}) == len(cycle)
            assert all(requests[i] == (b, row) for i, b, row in cycle)
        if layout == "kernel-skew" and bus_words <= banks:
            assert counts["fixed_chunks"] == counts["bus_lower_bound"]


def test_known_small_channel_and_wide_channel_controls():
    for channels, kernel, expected in [
        (16, (1, 3, 3), (3, 2)),
        (64, (3, 3, 3), (18, 14)),
        (256, (3, 3, 3), (54, 54)),
    ]:
        g = FeederGeometry(channels, 32, 16, kernel=kernel)
        actual = tuple(
            read_phase_counts(g.requests(layout=l), banks=128, bus_words=128)[
                "reordered"
            ]
            for l in ["linear", "kernel-skew"]
        )
        assert actual == expected


def test_more_banks_do_not_increase_the_aggregate_bus_width():
    g = FeederGeometry(256, 32, 16, banks=256)
    counts = read_phase_counts(
        g.requests(layout="kernel-skew"), banks=256, bus_words=128
    )
    assert counts["reordered"] == 18


@pytest.mark.parametrize(
    "bad",
    ["zero", "fractional", "boolean", "kernel", "fit", "origin", "layout", "requests"],
)
def test_rejects_undefined_or_out_of_range_inputs(bad):
    g = FeederGeometry(32, 16, 16)
    with pytest.raises(ValueError):
        if bad == "zero":
            replace(g, banks=0)
        elif bad == "fractional":
            replace(g, channels_words=1.5)
        elif bad == "boolean":
            replace(g, bus_words=True)
        elif bad == "kernel":
            replace(g, kernel=(1, 3))
        elif bad == "fit":
            replace(g, dilation=(1, 20, 1))
        elif bad == "origin":
            g.requests(layout="linear", origin=(0, 15, 0))
        elif bad == "layout":
            g.requests(layout="unknown")
        else:
            read_phase_counts([(128, 0)], banks=128, bus_words=128)
