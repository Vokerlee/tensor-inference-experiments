"""Sparse inverse matches an independent dense implementation and local costs."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_inverse_program import compile_inverse, evaluate, normalization_depths
from spatial_precision import haar


def test_all_single_cell_supports_and_detail_count_costs():
    for details in range(8):
        mask = 1 | (details << 1)
        program = compile_inverse(2, mask)
        count = details.bit_count()
        assert program.adds == (0, 2, 6, 8)[count]
        assert program.halves == (1, 2, 4, 4)[count]
    zero = compile_inverse(2, 0)
    assert zero.adds == zero.halves == 0
    assert not evaluate(zero, np.zeros((2, 2, 3), np.float32)).any()


@pytest.mark.parametrize("size", [2, 4, 8])
def test_random_sparse_vectors_match_dense_arithmetic(size):
    rng = np.random.default_rng(size)
    masks = [0, 1, (1 << size**2) - 1]
    masks.extend(
        sum(int(bit) << i for i, bit in enumerate(rng.integers(0, 2, size**2)))
        for _ in range(100)
    )
    for mask in masks:
        source = rng.normal(size=(size, size, 7)).astype(np.float32)
        for row in range(size**2):
            if not mask & (1 << row):
                source.reshape(size**2, -1)[row] = 0
        expected = haar(source[None], inverse=True)[0]
        actual = evaluate(compile_inverse(size, mask), source)
        np.testing.assert_array_equal(actual, expected)
        nonzero = expected != 0
        np.testing.assert_array_equal(
            actual.view(np.uint32)[nonzero], expected.view(np.uint32)[nonzero]
        )


def test_all_protected_ll_b4_masks_match_independent_cell_cost_formula():
    triples = [(1, 4, 5), (2, 8, 10), (3, 9, 11), (6, 12, 14), (7, 13, 15)]
    for detail_mask in range(1 << 15):
        mask = 1 | (detail_mask << 1)
        counts = [
            sum(bool(mask & (1 << index)) for index in triple) for triple in triples
        ]
        program = compile_inverse(4, mask)
        assert program.adds == sum((0, 2, 6, 8)[n] for n in counts)
        assert program.halves == sum((1, 2, 4, 4)[n] for n in counts)


def test_nonzero_omitted_rows_are_rejected():
    with pytest.raises(ValueError, match="omitted"):
        evaluate(compile_inverse(2, 1), np.ones((2, 2, 1), np.float32))


@pytest.mark.parametrize("size", [2, 4, 8])
def test_folded_normalization_has_no_half_nodes_on_normal_values(size):
    rng = np.random.default_rng(100 + size)
    for _ in range(50):
        active = rng.integers(0, 2, size**2).astype(bool)
        active[0] = True
        mask = sum(int(bit) << i for i, bit in enumerate(active))
        source = rng.normal(size=(size, size, 5)).astype(np.float32)
        source.reshape(size**2, -1)[~active] = 0
        program = compile_inverse(size, mask, True)
        scaled = np.ldexp(source, -normalization_depths(size)[..., None])
        actual = evaluate(program, scaled, require_normal=True)
        expected = haar(source[None], inverse=True)[0]
        np.testing.assert_array_equal(actual, expected)
        assert program.halves == 0
        assert program.adds == compile_inverse(size, mask).adds


def test_finite_subnormal_values_do_not_justify_normalization_reassociation():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    source = np.array([[[tiny], [tiny]], [[0], [0]]], np.float32)
    reference = haar(source[None], inverse=True)[0]
    scaled = np.ldexp(source, -normalization_depths(2)[..., None])
    candidate = evaluate(compile_inverse(2, 3, True), scaled)
    assert not np.array_equal(candidate, reference)
    with pytest.raises(ValueError, match="subnormal"):
        evaluate(compile_inverse(2, 3), source, require_normal=True)
