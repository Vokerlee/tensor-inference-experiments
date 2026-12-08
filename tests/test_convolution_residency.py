"""Independent cache/array replay, capacity maximality and F2 window identity."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution_context_headers import region_counts
from convolution_residency import Contract, Context, events, footprint, maximum_cohort


def context(index, rows):
    return Context(0, 0, index, 128, 128, np.asarray(rows, np.uint8))


def test_f2_offsets_are_not_interleaved_by_region():
    # Four offsets, three common regions. Only top-left region1 and bottom-right
    # region2 are live; integer division by4 would incorrectly choose0 and2.
    support = np.zeros(12, bool)
    support[[1, 11]] = True
    assert region_counts(support, 4, 3).tolist() == [0, 1, 1]
    for index in range(12):
        support[:] = False
        support[index] = True
        assert np.flatnonzero(region_counts(support, 4, 3)).tolist() == [index % 3]
    with pytest.raises(ValueError):
        region_counts(np.zeros(12, np.uint8), 4, 3)


@pytest.mark.parametrize("method", ["f2-local", "quadratic49", "complex46", "bf16-f4"])
@pytest.mark.parametrize("padded", [False, True])
def test_cohort_is_maximal_in_explicit_argument_and_result_inventory(method, padded):
    contract = Contract(700000, 900000, padded_source=padded)
    rows = maximum_cohort(method, 257, 129, 128, 4, contract)
    assert rows > 0
    for r in range(1, 129):
        inventory = footprint(method, 257, 129, r, 4, contract)
        fits = (
            inventory["argument_peak_bytes"] <= contract.argument_bytes
            and inventory["result_peak_bytes"] <= contract.result_bytes
        )
        assert fits == (r <= rows)
    chosen = footprint(method, 257, 129, rows, 4, contract)
    assert chosen["result"]["output_copy_bytes"] == 16 * rows * 128 * 4
    assert chosen["result"]["fixed_return_queue_bytes"] == 4096
    assert chosen["argument"]["weight_cache_bytes"] == 4 * chosen["weight_slot_bytes"]


def test_three_real_products_pay_three_programs_and_returns():
    contexts = tuple(context(i, [1, 1]) for i in range(3))
    got = events("complex46", contexts, 2, 3, "lru")
    assert got["pe_program_events"] == got["backing_fetch_events"] == 3
    assert got["array_vectors"] == 6
    assert got["ordinary_fixed_return_capacity_bytes"] == 6 * 512
    assert got["pe_program_padded_code_bytes"] == 3 * 32768


def test_argument_hit_still_programs_a_different_pe_context():
    contexts = (context(0, [1] * 5), context(1, [1] * 5))
    got = events("quadratic49", contexts, 1, 2, "lru")
    assert got["pe_program_events"] == 10
    assert got["backing_fetch_events"] == 2
    single = events("quadratic49", contexts[:1], 1, 1, "lru")
    assert single["cohort_context_visits"] == 5
    assert single["pe_program_events"] == single["backing_fetch_events"] == 1
    assert single["array_vectors"] == 5


def test_sparse_context_visits_match_independent_list_and_lru_cache():
    contexts = (
        context(0, [1, 0, 1, 1]),
        context(1, [1, 1, 0, 0]),
        context(2, [0, 1, 1, 0]),
    )
    references = [0, 1, 1, 2, 0, 2, 0]
    programmed, active, cache, misses = [], None, [], 0
    for item in references:
        if item == active:
            continue
        active = item
        programmed.append(item)
        if item in cache:
            cache.remove(item)
        else:
            misses += 1
            if len(cache) == 2:
                cache.pop(0)
        cache.append(item)
    got = events("quadratic49", contexts, 1, 2, "lru")
    assert got["pe_program_events"] == len(programmed)
    assert got["backing_fetch_events"] == misses
    optimal = events("quadratic49", contexts, 1, 2, "min")
    assert optimal["backing_fetch_events"] <= misses


def test_no_work_does_not_remove_storage_or_create_phantom_loads():
    got = events("quadratic49", (context(0, [0, 0]),), 1, 1, "lru")
    assert all(v == 0 for v in got.values())
    inventory = footprint("quadratic49", 128, 128, 2, 1, Contract(1 << 20, 1 << 20))
    assert inventory["result_peak_bytes"] > 0
    assert maximum_cohort("quadratic49", 128, 128, 2, 1, Contract(1, 1)) == 0


@pytest.mark.parametrize("mutation", ["duplicate", "length", "too-large"])
def test_ambiguous_or_unbounded_contexts_reject(mutation):
    contexts = (context(0, [1, 1]), context(1, [1, 1]))
    cohort = 1
    if mutation == "duplicate":
        contexts = (contexts[0], contexts[0])
    elif mutation == "length":
        contexts = (contexts[0], context(1, [1]))
    else:
        contexts = (context(0, [1] * 1000001),)
    with pytest.raises(ValueError):
        events("quadratic49", contexts, cohort, 1, "lru")
