"""Independent saved-cost admission replay, without sorter or selector imports.

Recorded source costs are checked for consistency, not rederived from hidden
network activations. Integer-code observer tests establish their separate scope.
"""

import numpy as np


def verify(call, arrays, case, size, method):
    if "source_order_comparators" not in call:
        return 0
    prefix = call["trace_prefix"]
    widths = arrays[prefix + "-widths"]
    active = "energy-t" in case and widths.size > 0
    if not active:
        for key in (
            "source_order_comparators",
            "source_order_key_bits",
            "source_order_tag_bits",
            "source_order_network_depth",
            "source_order_leading_bit_values",
            "source_drop_admissions",
        ):
            assert call[key] == 0
        return 0
    tiles, count = widths.shape
    costs = arrays[prefix + "-omission_upper_error"]
    indices = arrays[prefix + "-drop_indices"]
    lower = arrays[prefix + "-lower_coefficient_norm"]
    upper = arrays[prefix + "-upper_coefficient_error"]
    assert costs.dtype == np.uint64 and costs.shape == widths.shape
    assert indices.dtype == np.uint8 and indices.shape == widths.shape
    np.testing.assert_array_equal(
        np.sort(indices, axis=1), np.tile(np.arange(count), (tiles, 1))
    )
    protected = not case.startswith("identity")
    if protected:
        assert np.all(indices[:, -1] == 0) and np.all(widths[:, 0] == 8)
    if method == "fixed":
        priority = sorted(
            range(int(protected), count),
            key=lambda i: (-max((i // size).bit_length(), (i % size).bit_length()), i),
        ) + ([0] if protected else [])
        expected = np.tile(priority, (tiles, 1))
        key_bits = tags = depth = comparisons = leading = 0
    else:
        assert (
            method in ("ascending", "leading-bit")
            and size == 4
            and np.all(costs < 2**63)
        )
        if method == "leading-bit":
            keys = np.fromiter(
                (int(value).bit_length() for value in costs.ravel()), dtype=np.uint64
            ).reshape(costs.shape)
            sentinel, key_bits, leading = 127, 7, tiles * 16
        else:
            keys, sentinel, key_bits, leading = costs.copy(), 2**63, 64, 0
        if protected:
            keys[:, 0] = sentinel
        expected = np.argsort(keys, axis=1, kind="stable")
        tags, depth, comparisons = 4, 10, tiles * 63
    np.testing.assert_array_equal(indices, expected)
    assert call["source_order_comparators"] == comparisons
    assert call["source_order_key_bits"] == key_bits
    assert call["source_order_tag_bits"] == tags
    assert call["source_order_network_depth"] == depth
    assert call["source_order_leading_bit_values"] == leading
    assert call["source_drop_admissions"] == tiles * (count - int(protected))
    ceiling = lower >> int(case.rsplit("t", 1)[1])
    spent = np.zeros(tiles, np.uint64)
    dropped = np.zeros_like(widths, bool)
    rows = np.arange(tiles)
    for position in range(count - int(protected)):
        index = indices[:, position]
        cost = costs[rows, index]
        accept = spent + cost <= ceiling
        dropped[rows[accept], index[accept]] = True
        spent[accept] += cost[accept]
    np.testing.assert_array_equal(dropped, widths == 0)
    assert np.all(spent <= upper) and np.all(upper <= ceiling)
    return tiles
