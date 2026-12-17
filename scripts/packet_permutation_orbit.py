"""Optimize scalar readouts over shared within-packet permutations."""

from itertools import permutations, product

import numpy as np
from scipy.optimize import linear_sum_assignment

from source_moment_bounds import exact_scalar_radius


def groups(direction, packet_width, parts, layout, word_width=32):
    """Share one static lane-to-group choice across all residual streams."""
    _, width = direction.shape
    if width % packet_width or packet_width % word_width or word_width % parts:
        raise ValueError('packet and word widths must admit equal groups')
    labels = np.empty(width, dtype=np.int64)
    for packet, start in enumerate(range(0, width, packet_width)):
        values = direction[:, start:start + packet_width]
        if layout == 'contiguous' or parts == 1:
            score = np.arange(packet_width)
        else:
            centered = values - values.mean(axis=1, keepdims=True)
            axis = np.linalg.eigh(centered @ centered.T)[1][:, -1]
            # Select an orientation independently of LAPACK's sign choice.
            axis *= np.sign(axis[np.argmax(abs(axis))])
            score = axis @ values
        stride = word_width if layout == 'balanced' else packet_width
        for word in range(0, packet_width, stride):
            order = np.argsort(score[word:word + stride], kind='stable') + word + start
            labels[order] = packet * parts + np.repeat(np.arange(parts), stride // parts)
    return labels


def refine(labels, codes=None):
    """An offline restriction to tuples with identical candidate code values."""
    if codes is None:
        return labels
    entries = np.column_stack((labels, codes.T))
    _, ids = np.unique(entries, axis=0, return_inverse=True)
    return ids


def extremes(direction, residuals, labels):
    """Return attaining reorderings for the min and max scalar error."""
    p, width = residuals.shape
    low = np.arange(width)
    high = low.copy()
    order = np.argsort(labels, kind='stable')
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    for members in np.split(order, boundaries):
        if len(members) < 2:
            continue
        d = direction[:, members]
        e = residuals[:, members]
        if p == 1:
            target = members[np.argsort(d[0], kind='stable')]
            source = members[np.argsort(e[0], kind='stable')]
            low[target], high[target] = source[::-1], source
        else:
            costs = d.T @ e
            _, lower = linear_sum_assignment(costs)
            _, upper = linear_sum_assignment(costs, maximize=True)
            low[members], high[members] = members[lower], members[upper]
    return [(float(np.sum(direction * residuals[:, order])), order) for order in (low, high)]


def conditioned_interval(direction, residuals, labels):
    """Use group sums with marginal energies or full source Gram."""
    values = np.column_stack([residuals[:, labels == group].mean(axis=1)
                              for group in range(int(labels.max()) + 1)])[:, labels]
    centered = np.column_stack([direction[:, labels == group].mean(axis=1)
                                for group in range(int(labels.max()) + 1)])[:, labels]
    exact_center = float(np.sum(centered * values))
    remaining = residuals - values
    tail = direction - centered
    # The independent-stream bound needs no cross products. The full Gram
    # shares the same position-sensitive sums with that cheaper observer.
    independent = float(np.linalg.norm(tail, axis=1) @ np.linalg.norm(remaining, axis=1))
    radius = exact_scalar_radius(tail.T, remaining @ remaining.T)
    assert radius <= independent * (1 + 1e-10) + 1e-12
    return (exact_center - radius, exact_center + radius), (exact_center - independent, exact_center + independent)


def reduction_price(labels, streams, parts, layout, word_width=32):
    size = int(labels.max()) + 1
    fanin = max(int(np.bincount(labels[i:i + word_width]).max())
                for i in range(0, len(labels), word_width))
    return dict(words=streams*size, additions=streams*(len(labels)-size), word_peak=fanin,
                static_label_bytes=(len(labels)*((parts-1).bit_length())+7)//8 if layout != 'contiguous' else 0)


def controls():
    rng = np.random.default_rng(20261217)
    checked = 0
    for streams, shape in product((1, 2, 4), ((0, 0, 0, 0, 0), (0, 0, 1, 1, 1), (0, 1, 2, 3, 4))):
        labels = np.array(shape)
        classes = [np.flatnonzero(labels == label) for label in sorted(set(labels))]
        for _ in range(16):
            weight = rng.integers(-5, 6, size=(streams, len(labels)))
            values = rng.integers(-4, 5, size=weight.shape)
            tested = []
            for choice in product(*(permutations(group) for group in classes)):
                order = np.arange(len(labels))
                for members, selected in zip(classes, choice, strict=True):
                    order[members] = selected
                tested.append(int(np.sum(weight*values[:, order])))
            (lo, _), (hi, _) = extremes(weight, values, labels)
            assert (lo, hi) == (min(tested), max(tested))
            for a, b in conditioned_interval(weight, values, labels):
                assert a <= lo + 1e-10 and b + 1e-10 >= hi
            checked += len(tested)
    return checked


def balanced_controls():
    rng = np.random.default_rng(20261217)
    checked = 0
    for parts in (2, 4):
        word_size = 4
        ranks = tuple(dict.fromkeys(permutations(np.repeat(np.arange(parts), word_size // parts))))
        for _ in range(12):
            v = rng.integers(-9, 10, size=2 * word_size)
            observed = groups(v.reshape(1, -1), len(v), parts, 'balanced', word_width=word_size)

            def score(labels):
                sizes = len(v) // parts
                counts = np.bincount(labels)
                assert all(n == sizes for n in counts)
                sums = [sum(int(a) for a, i in zip(v, labels, strict=True) if i == g) for g in range(parts)]
                return sum(value**2 for value in sums)

            incumbent = score(observed)
            for left, right in product(ranks, repeat=2):
                assert score(left + right) <= incumbent
                checked += 1
    return checked
