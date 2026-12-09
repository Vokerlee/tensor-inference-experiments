"""Independent exact-integer execution and adverse admission-boundary checks."""

from copy import deepcopy

import numpy as np
import pytest

from filter_catalogue import canonical, generate
from filter_catalogue_runtime import algorithm_cost, prepared_sources, validate_algorithms


@pytest.fixture(scope="module")
def algorithms():
    result = generate()["algorithms"]
    validate_algorithms(result)
    return result


def forms_for(algorithms):
    return sorted({canonical(term["source"]) for algorithm in algorithms for term in algorithm["terms"]})


def test_invalid_catalogue_is_rejected(algorithms):
    altered = deepcopy(algorithms[:1])
    altered[0]["terms"][0]["source"] = (2, 0, 0, 0)
    with pytest.raises(ValueError, match="bounded ternary"):
        validate_algorithms(altered)
    altered[0]["terms"][0]["source"] = (1, 0, 0, 0)
    altered[0]["terms"][0]["output"] = tuple(-value for value in altered[0]["terms"][0]["output"])
    with pytest.raises(ValueError, match="coefficient tensor"):
        validate_algorithms(altered)
    with pytest.raises(ValueError, match="duplicate"):
        validate_algorithms([algorithms[0], algorithms[0]])


@pytest.mark.parametrize("k", [128, 256])
def test_prefix_guard_matches_independent_integer_outputs(algorithms, k):
    rng = np.random.default_rng(20261209 + k)
    checked, rejected = 0, 0
    for pattern in range(5):
        rows, outputs = 8, 4
        codes = rng.integers(-31, 32, (4, rows, 1, k), dtype=np.int16)
        if pattern in (1, 2):
            codes = rng.integers(100, 126, codes.shape, dtype=np.int16)
            codes[2] = codes[1] + rng.integers(-2, 3, (rows, 1, k), dtype=np.int16)
            if pattern == 2:
                codes[[0, 3]] *= -1
        if pattern == 3:
            codes *= rng.integers(0, 2, (4, rows, 1, 1), dtype=np.int16)
        if pattern == 4:
            codes[:] = 0
        base = (-50, -20, 0, 20, 49)[pattern]
        exponents = base + rng.integers(0, 2, (4, rows, 1), dtype=np.int32)
        active = np.any(codes, axis=-1)
        exponents = np.where(active, exponents, 0).astype(np.int32)
        prepared, domain = prepared_sources(codes, exponents, forms_for(algorithms))
        minimum = np.min(np.where(active, exponents, 1000), axis=0)[:, 0]
        minimum = np.where(active.any(axis=0)[:, 0], minimum, 0)
        shifts = np.where(active[:, :, 0], exponents[:, :, 0] - minimum, 0)
        fine = np.left_shift(codes[:, :, 0].astype(np.int64), shifts[..., None])
        weights = rng.integers(-63, 64, (3, k, outputs), dtype=np.int64)
        scales = np.array([-50, -10, 10, 50], dtype=np.int32)
        exact = np.stack([sum(fine[output + tap] @ weights[tap] for tap in range(3))
                          for output in range(2)])
        reference = np.ldexp(exact.astype(np.float32), minimum[None, :, None] + scales[None, None])
        physical = np.ldexp(fine.astype(np.float32), minimum[None, :, None])
        direct = np.stack([sum(np.ldexp(physical[output + tap] @ weights[tap].astype(np.float32), scales)
                               for tap in range(3)) for output in range(2)])
        np.testing.assert_array_equal(direct.view(np.uint32), reference.view(np.uint32))
        for algorithm in algorithms:
            _, legal = algorithm_cost(algorithm, prepared, domain, k)
            admitted = np.flatnonzero(legal[:, 0])
            rejected += rows - len(admitted)
            actual = np.zeros((2, len(admitted), outputs), dtype=np.float32)
            for term in algorithm["terms"]:
                source = np.einsum("i,irk->rk", term["source"], fine[:, admitted], dtype=np.int64)
                weight = np.einsum("i,ikn->kn", term["weight"], weights, dtype=np.int64)
                product = np.ldexp(source.astype(np.float32), minimum[admitted, None]) @ weight.astype(np.float32)
                product = np.ldexp(product, scales)
                for output in range(2):
                    actual[output] += term["output"][output] * product
            np.testing.assert_array_equal(actual.view(np.uint32), reference[:, admitted].view(np.uint32))
            checked += actual.size
    assert checked > 8000 and rejected > 500


def test_inactive_scale_metadata_and_invalid_source_domain(algorithms):
    codes = np.zeros((4, 1, 1, 128), dtype=np.int16)
    codes[1] = 20
    exponents = np.array([-50, 20, 50, -20], dtype=np.int32).reshape(4, 1, 1)
    prepared, domain = prepared_sources(codes, exponents, forms_for(algorithms))
    assert domain.all()
    assert all(algorithm_cost(algorithm, prepared, domain, 128)[1].all() for algorithm in algorithms)
    codes[2] = 1
    prepared, domain = prepared_sources(codes, exponents, forms_for(algorithms))
    assert not domain.any()
    assert all((algorithm_cost(algorithm, prepared, domain, 128)[0] == 100).all() for algorithm in algorithms)
    codes[0, 0, 0, 0] = 128
    with pytest.raises(ValueError):
        prepared_sources(codes, exponents, forms_for(algorithms))
