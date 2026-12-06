from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import producer_fixed_headroom
from headroom_window_probe import transformed
from producer_dynamic_headroom import Provider, UncertifiedAlignment, headers
from producer_exact_winograd import tile_major
from producer_fixed_headroom import window_cells
from producer_zero_headers import quantize
from winograd_headroom_policy import reconcile


def sample():
    rng = np.random.default_rng(907)
    values = rng.normal(size=(2, 257, 6, 6)).astype(np.float32)
    values *= np.exp2(rng.integers(0, 7, (2, 1, 6, 6))).astype(np.float32)
    return quantize(torch.from_numpy(values).bfloat16().float())


@pytest.mark.parametrize("observer", ("l1-log", "exponent-only", "energy-log"))
@pytest.mark.parametrize("tolerance_bits", (4, 5))
def test_selected_windows_match_independent_transform_and_bound(
    observer, tolerance_bits
):
    tagged = sample()
    provider = Provider(tagged, observer=observer, tolerance_bits=tolerance_bits)
    for first in (0, 256):
        actual = provider(tagged.grid, first)
        stripe, codes, exponents = window_cells(tagged.grid, first)
        records = actual.statistics["selection"]["selections"]
        aligned = np.empty(codes.shape, np.int32)
        reference = np.empty(codes.shape[:2], np.int32)
        for row, record in enumerate(records):
            value, e = reconcile(
                codes[row : row + 1], exponents[row : row + 1], record["headroom"]
            )
            aligned[row], reference[row] = value[0], e[0]
            assert record["alignment_upper_q32"] <= record["energy_lower_q32"] >> (
                2 * tolerance_bits
            )
        expected_codes, expected_exponents = transformed(aligned, reference)
        np.testing.assert_array_equal(
            actual.codes, tile_major(expected_codes, stripe.shape[0], planes=True)
        )
        np.testing.assert_array_equal(
            actual.exponents,
            tile_major(expected_exponents, stripe.shape[0], planes=True),
        )
        repeated = provider(tagged.grid, first)
        assert repeated.statistics == actual.statistics
        np.testing.assert_array_equal(repeated.codes, actual.codes)
        selection = actual.statistics["selection"]
        assert sum(selection["selected_headroom_histogram"].values()) == 8
        assert selection["source_windows"] == len(records) == 8
        assert (
            selection["producer_cells_in_patch_grid"]
            == 2 * ((stripe.shape[1] + 127) // 128) * 36
        )
    assert set(provider.decisions) == {0, 256}


def test_selection_finishes_before_only_one_separable_transform(monkeypatch):
    tagged = sample()
    provider = Provider(tagged, observer="l1-log", tolerance_bits=4)
    original = producer_fixed_headroom._axis
    calls = []

    def axis(*args, **kwargs):
        assert 0 in provider.decisions
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(producer_fixed_headroom, "_axis", axis)
    provider(tagged.grid, 0)
    assert len(calls) == 2


def test_exponent_observer_uses_quantizer_tags_without_code_scan():
    class ForbiddenCodes:
        def numpy(self):
            raise AssertionError("exponent-only observer must not scan codes")

    tagged = quantize(torch.zeros(1, 128, 6, 6))
    lightweight = SimpleNamespace(
        grid=SimpleNamespace(exponents=tagged.grid.exponents, codes=ForbiddenCodes()),
        headers=tagged.headers,
    )
    assert headers(lightweight, "exponent-only").shape == (1, 1, 6, 6)


def test_uncertified_window_stops_before_transform_and_never_uses_h6(monkeypatch):
    values = torch.full((1, 128, 6, 6), 127.0)
    values[:, :, 0, 0] = 16256.0
    tagged = quantize(values)
    provider = Provider(tagged, observer="l1-log", tolerance_bits=15)

    def forbidden(*args, **kwargs):
        raise AssertionError("uncertified input must not reach the transform")

    monkeypatch.setattr(producer_fixed_headroom, "_axis", forbidden)
    with pytest.raises(UncertifiedAlignment, match="no h0..h6"):
        provider(tagged.grid, 0)


def test_wrong_grid_and_invalid_options_reject():
    tagged = sample()
    provider = Provider(tagged, observer="l1-log", tolerance_bits=4)
    with pytest.raises(ValueError, match="different producer grid"):
        provider(sample().grid, 0)
    for mode, p in (("unknown", 4), ("l1-log", 0), ("l1-log", True)):
        with pytest.raises(ValueError):
            Provider(tagged, observer=mode, tolerance_bits=p)
