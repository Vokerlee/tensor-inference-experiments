"""Current-source admissibility and product counts for bounded short filters.

No receiving matrix multiplication is performed by this planner. Its exactness
contract is binary32 with W7 kernels sharing one POT scale across taps for each
output channel, source/weight exponents in [-50, 50] and unchanged cross-K order.
It does not certify arbitrary MMA arithmetic or model-level quantization error.
"""

from collections import defaultdict

import numpy as np

from filter_catalogue import canonical, signature
from single_mix_filter import validate


def validate_algorithms(algorithms):
    """Reject unsafe coefficient alphabets and incorrect coefficient tensors."""
    expected = np.zeros((2, 4, 3), dtype=np.int64)
    for output in range(2):
        for tap in range(3):
            expected[output, output + tap, tap] = 1
    signatures = set()
    if not algorithms:
        raise ValueError("a nonempty catalogue is required")
    for algorithm in algorithms:
        terms = algorithm["terms"]
        if len(terms) != 5:
            raise ValueError("exactly five terms required")
        actual = np.zeros_like(expected)
        for term in terms:
            vectors = []
            for name, size in (("source", 4), ("weight", 3), ("output", 2)):
                value = np.asarray(term[name])
                if (value.shape != (size,) or value.dtype.kind != "i"
                        or np.any(np.abs(value) > 1) or not 1 <= np.abs(value).sum() <= 2):
                    raise ValueError("nonzero bounded ternary forms required")
                vectors.append(value.astype(np.int64))
            source, weight, output = vectors
            actual += output[:, None, None] * source[None, :, None] * weight[None, None, :]
        if not np.array_equal(actual, expected):
            raise ValueError("incorrect short-filter coefficient tensor")
        key = signature([(term["source"], term["weight"], term["output"]) for term in terms])
        if key in signatures:
            raise ValueError("duplicate normalized algorithm")
        signatures.add(key)


def prepared_sources(codes, exponents, forms):
    """Form narrow signed vectors, ignoring scale metadata of inactive sources.

    Temporary shifts are clamped only for rows already excluded by the domain
    mask. Callers must never use those temporaries as legal computations.
    """
    codes, exponents = validate(codes, exponents)
    codes = codes.astype(np.int16)
    active = np.any(codes != 0, axis=-1)
    minimum = np.min(np.where(active, exponents, 1000), axis=0)
    maximum = np.max(np.where(active, exponents, -1000), axis=0)
    minimum = np.where(active.any(axis=0), minimum, 0)
    in_domain = maximum - minimum <= 1
    prepared = {}
    for form in forms:
        if (len(form) != 4 or any(value not in (-1, 0, 1) for value in form)
                or not 1 <= sum(map(abs, form)) <= 2):
            raise ValueError("bounded nonzero source form required")
        indices = [index for index, value in enumerate(form) if value]
        anchor = np.min(np.where(active[indices], exponents[indices], 1000), axis=0)
        anchor = np.where(active[indices].any(axis=0), anchor, 0)
        value = np.zeros_like(codes[0], dtype=np.int16)
        for index in indices:
            shift = np.where(active[index], exponents[index] - anchor, 0)
            value += form[index] * np.left_shift(codes[index], np.clip(shift, 0, 1)[..., None])
        absolute = np.max(np.abs(value), axis=-1)
        scaled = np.left_shift(absolute.astype(np.int32), np.clip(anchor - minimum, 0, 1))
        prepared[tuple(form)] = dict(values=value, maximum=absolute, anchor=anchor,
                                    scaled_maximum=scaled)
    return prepared, in_domain


def algorithm_cost(algorithm, prepared, domain, k):
    """Count products after zero/equal/opposite reuse, or 100 when inadmissible.

    Reusing equal codes with different anchors requires separate scaled output
    contributions. That reconstruction and bank/observer work are not free in a
    hardware cost model; this function reports product opportunities only.
    """
    if k not in (128, 256):
        raise ValueError("K128 or K256 required")
    legal = domain.copy()
    growth = np.zeros((2, *domain.shape), dtype=np.int32)
    by_weight = defaultdict(list)
    for term in algorithm["terms"]:
        current = prepared[canonical(term["source"])]
        legal &= current["maximum"] <= 127
        for output in range(2):
            growth[output] += (abs(term["output"][output]) * sum(map(abs, term["weight"]))
                               * current["scaled_maximum"])
        by_weight[tuple(term["weight"])].append(current["values"])
    # Absolute sums bound EVERY product/reconstruction prefix on the common
    # fine grid, not only the final value. Kernel codes have magnitude <=63.
    legal &= np.max(growth, axis=0).astype(np.int64) * 63 * k < 2**24
    cost = np.zeros(domain.shape, dtype=np.int8)
    for values in by_weight.values():
        first = values[0]
        cost += np.any(first != 0, axis=-1)
        if len(values) > 2:
            raise ValueError("at most two terms per normalized weight bank required")
        if len(values) == 2:
            second = values[1]
            cost += np.any(second != 0, axis=-1) & ~(
                np.all(first == second, axis=-1) | np.all(first == -second, axis=-1)
            )
    return np.where(legal, cost, 100).astype(np.int8), legal
