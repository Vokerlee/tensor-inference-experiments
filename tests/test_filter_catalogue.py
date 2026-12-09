"""Independent coefficient and finite execution checks of generated schemes."""

import numpy as np

from filter_catalogue import generate


def test_generated_coefficient_tensor():
    catalogue = generate()
    expected = np.zeros((2, 4, 3), dtype=np.int64)
    for output in range(2):
        for tap in range(3):
            expected[output, output + tap, tap] = 1
    for algorithm in catalogue["algorithms"]:
        actual = np.zeros_like(expected)
        for term in algorithm["terms"]:
            s, w, p = (np.array(term[key]) for key in ("source", "weight", "output"))
            actual += p[:, None, None] * s[None, :, None] * w[None, None, :]
        np.testing.assert_array_equal(actual, expected)
    assert len(catalogue["algorithms"]) == 46
    assert sum(row["combinations"] for row in catalogue["hyperplane_groups"]) == 1626


def test_generated_schemes_match_independent_integer_outputs():
    rng = np.random.default_rng(20261209)
    source = rng.integers(-31, 32, (4, 8, 128), dtype=np.int64)
    weights = rng.integers(-63, 64, (3, 128, 4), dtype=np.int64)
    expected = np.stack([
        sum(source[output + tap] @ weights[tap] for tap in range(3))
        for output in range(2)
    ]).astype(np.float32)
    for algorithm in generate()["algorithms"]:
        actual = np.zeros_like(expected)
        for term in algorithm["terms"]:
            current = np.einsum("i,imk->mk", term["source"], source, dtype=np.int64)
            kernel = np.einsum("i,ikn->kn", term["weight"], weights, dtype=np.int64)
            result = current.astype(np.float32) @ kernel.astype(np.float32)
            for output in range(2):
                actual[output] += term["output"][output] * result
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
