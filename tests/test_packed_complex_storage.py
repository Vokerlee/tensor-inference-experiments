"""Source sharing, conservative prefix lifetime and maximal complete inventories."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution_residency import Contract
from joint_column_storage import JointColumnContract
from packed_complex_storage import COMPLEX, Modes, footprint, maximum_cohort


@pytest.mark.parametrize("padded", [False, True])
def test_shared_source_is_one_packed_operand_per_complex_pair(padded):
    contract = JointColumnContract(
        memory=Contract(2**21, 2**21, padded_source=padded, queue_vectors=32)
    )
    modes = Modes(128, frozenset((0, i, j) for i, j in COMPLEX))
    old = contract.footprint(128, 128, 16)
    new = footprint(modes, 128, 16, contract)
    assert (
        new["argument"]["source_code_bytes"] == (26 * 256 if padded else 36 * 128) * 16
    )
    assert old["argument"]["source_code_bytes"] == 46 * (256 if padded else 128) * 16
    assert (
        new["argument"]["source_scale_bytes"] == old["argument"]["source_scale_bytes"]
    )
    assert (
        new["argument"]["source_support_bytes"]
        == old["argument"]["source_support_bytes"]
    )
    assert (
        new["argument"]["weight_cache_bytes"] == old["argument"]["weight_cache_bytes"]
    )
    assert new["argument"]["packed_mode_descriptor_bytes"] >= 160
    assert new["argument"]["packed_input_scratch_bytes"] == 256
    assert new["result"] == old["result"]


def test_prefix_lifetime_is_retained_unless_every_complex_context_is_packed():
    contract = JointColumnContract()
    all_modes = Modes(128, frozenset((0, i, j) for i, j in COMPLEX))
    old = contract.footprint(128, 7, 3)
    new = footprint(all_modes, 7, 3, contract, direct_components=True)
    assert new["result"]["raw_prefix_bytes"] == 0
    assert new["result"]["prefix_tag_reservation_bytes"] == 0
    partial = Modes(128, frozenset(list(all_modes.selected)[:1]))
    limited = footprint(partial, 7, 3, contract, direct_components=True)
    assert limited["result"]["raw_prefix_bytes"] == old["result"]["raw_prefix_bytes"]
    mixed = Modes(384, frozenset((256, i, j) for i, j in COMPLEX))
    assert not mixed.all_complex
    assert (
        footprint(mixed, 7, 3, contract, direct_components=True)["result"][
            "raw_prefix_bytes"
        ]
        > 0
    )


@pytest.mark.parametrize("argument", [2**19, 2**20, 2**21])
@pytest.mark.parametrize("direct_components", [False, True])
def test_admitted_cohort_and_next_rejection_have_complete_budget_checks(
    argument, direct_components
):
    contract = JointColumnContract(memory=Contract(argument, 2**21, queue_vectors=32))
    modes = Modes(128, frozenset((0, i, j) for i, j in COMPLEX))
    cohort = maximum_cohort(
        modes, 128, 1024, contract, direct_components=direct_components
    )
    use = footprint(modes, 128, cohort, contract, direct_components=direct_components)
    assert use["argument_peak_bytes"] == sum(use["argument"].values()) <= argument
    assert use["result_peak_bytes"] == sum(use["result"].values()) <= 2**21
    if cohort < contract.region_limit:
        after = footprint(
            modes, 128, cohort + 1, contract, direct_components=direct_components
        )
        assert (
            after["argument_peak_bytes"] > argument
            or after["result_peak_bytes"] > 2**21
        )


def test_illegal_k_expansion_and_noncomplex_coordinates_are_rejected():
    with pytest.raises(ValueError):
        Modes(256, frozenset({(0, 0, 3)}))
    with pytest.raises(ValueError):
        Modes(128, frozenset({(0, 0, 0)}))
    with pytest.raises(ValueError):
        Modes(128, frozenset({(256, 0, 3)}))
