"""Code aliases must reduce real retained storage without aliasing scale values."""

from dataclasses import replace
from pathlib import Path
import sys
import weakref

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from block_scale_formats import Weights
from encoded_weight_bank import share


def operands():
    generator = torch.Generator().manual_seed(7403)
    b = torch.randint(-127, 128, (5, 512, 129), generator=generator, dtype=torch.int8)
    second = Weights(b, torch.ones(5, 2, 129), 257, 256, "linear")
    first = Weights(
        b[[3, 0]].clone(), torch.full((2, 2, 129), 0.25), 257, 256, "linear"
    )
    return first, second


def test_real_bank_reuses_storage_and_retains_independent_scale_exception():
    first, second = operands()
    first.scales[0, 1, 7] = torch.nextafter(
        first.scales[0, 1, 7], torch.tensor(float("inf"))
    )
    original = weakref.ref(first.codes)
    result = share(first, second, [3, 0])
    assert result.bank.codes is second.codes
    assert result.first.bank is result.second.bank
    assert result.first.scales is first.scales
    assert result.first.scales[0, 1, 7] != second.scales[3, 1, 7] / 4
    assert result.accepted_aliases == (True, True)
    assert result.bank.storage_bytes == second.codes.untyped_storage().nbytes()
    assert result.preparation_new_code_copy_bytes == 0
    del first
    assert original() is None  # The first code copy is genuinely unreferenced.
    assert not hasattr(result.first, "codes")


def test_partial_reads_preserve_logical_codes_and_charge_real_gathers():
    first, second = operands()
    result = share(first, second, [3, 0])
    for group in range(2):
        a = result.first.read_group(group)
        b = result.second.read_group(group)
        assert torch.equal(a.codes, first.codes[:, group * 256 : (group + 1) * 256])
        assert torch.equal(b.codes, second.codes[:, group * 256 : (group + 1) * 256])
        assert a.gathered_code_values == 2 * 256 * 129
        assert b.gathered_code_values == 0
    assert result.bank.panel_nonzero.shape == (5, 2, 2)


def test_mismatching_candidate_is_preserved_as_a_separate_plane():
    first, second = operands()
    first.codes[0, 0, 0] += 1 if first.codes[0, 0, 0] < 127 else -1
    result = share(first, second, [3, 0])
    assert result.accepted_aliases == (False, True)
    assert result.first.plane_ids == (5, 0)
    assert torch.equal(result.bank.codes[5], first.codes[0])
    assert torch.equal(result.bank.codes[:5], second.codes)
    assert result.preparation_new_code_copy_bytes == 7 * 512 * 129
    assert result.bank.storage_bytes == 6 * 512 * 129
    assert result.second.read_group(0).gathered_code_values == 0


def test_existing_storage_aliases_are_not_counted_as_two_independent_copies():
    _, second = operands()
    first = replace(second, codes=second.codes[:2], scales=second.scales[:2])
    result = share(first, second, [0, 1])
    assert result.independent_code_bytes == second.codes.untyped_storage().nbytes()
    assert result.bank.storage_bytes == result.independent_code_bytes


def test_static_nonzero_flags_include_group_and_output_panel_tails():
    first, second = operands()
    second.codes.zero_()
    first.codes.zero_()
    second.codes[3, 300, 128] = 1
    first.codes[0, 300, 128] = 1
    result = share(first, second, [3, 0])
    expected = torch.zeros(5, 2, 2, dtype=torch.bool)
    expected[3, 1, 1] = True
    assert torch.equal(result.bank.panel_nonzero, expected)


@pytest.mark.parametrize("mapping", [[3], [3, 5], [-2, 0], [True, 0]])
def test_invalid_candidate_maps_are_rejected(mapping):
    with pytest.raises(ValueError, match="candidate plane"):
        share(*operands(), mapping)


def test_scale_or_shape_contracts_are_checked():
    first, second = operands()
    with pytest.raises(ValueError, match="positive-scale"):
        share(replace(first, scales=torch.zeros_like(first.scales)), second, [3, 0])
    with pytest.raises(ValueError, match="geometry"):
        share(replace(first, channels=258), second, [3, 0])
