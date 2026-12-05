from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scale_memory_layout import Format, Writer, read_pair, write_cells


@pytest.mark.parametrize("layout", ["inline", "planar", "swizzled"])
def test_mapping_preserves_every_word_without_aliases_or_unpriced_padding(layout):
    for cells in (1, 3, 64, 65, 127, 128, 129, 257):
        f = Format(cells, layout)
        physical = {f.physical(w) for w in range(f.logical_words)}
        assert len(physical) == f.logical_words
        assert min(physical) >= 0 and max(physical) < f.reserved_words
        if layout != "swizzled":
            assert len(physical) == f.reserved_words


def test_inline_headers_break_even_pair_codes_but_cold_metadata_also_costs():
    for layout in ("inline", "planar", "swizzled"):
        f = Format(128, layout)
        assert read_pair(f, 0)["phases"] == 2  # 130 words on128-word bus.
        assert read_pair(f, 0, cached_scales=True)["phases"] == (
            2 if layout == "inline" else 1
        )


def test_one_deferred_scale_needs_actual_spare_bus_capacity():
    f = Format(128, "planar")
    immediate = write_cells(f, Writer(policy="immediate"))
    narrow = write_cells(f, Writer(policy="deferred"))
    wide = write_cells(f, Writer(words_per_phase=66, policy="deferred"))
    assert immediate["phases"] > 128
    assert narrow["phases"] > 128
    assert wide["phases"] <= 129 and wide["pending_peak"] == 1
    assert narrow["producer_stalls"] > 0


def test_swizzled_immediate_writer_uses_one_phase_per_cell_including_bank_wrap():
    for cells in range(1, 260):
        f = Format(cells, "swizzled")
        r = write_cells(f, Writer())
        assert r["phases"] == cells and r["pending_peak"] == 0
        assert r["writes"] == cells * 65


@pytest.mark.parametrize("bus", [64, 65, 66, 128])
def test_writer_backpressure_tail_and_producer_gaps(bus):
    for layout in ("inline", "planar", "swizzled"):
        f = Format(65, layout)
        for policy in ("immediate", "deferred"):
            r = write_cells(f, Writer(bus, 3, 1, policy))
            assert r["writes"] == f.logical_words
            assert r["ingress_peak"] <= 1
            assert r["phases"] >= 3 * (f.cells - 1) + 1


def test_invalid_interfaces_and_scalar_tail():
    with pytest.raises(ValueError):
        Format(0)
    with pytest.raises(ValueError):
        Writer(words_per_phase=63)
    assert read_pair(Format(1, "planar"), 0)["reads"] == 65
    assert asdict(Format(1))["layout"] == "inline"
