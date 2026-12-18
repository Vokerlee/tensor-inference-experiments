"""Rearrange finite source values within equal-code classes of a packet."""

from collections import defaultdict


def rearranged(source, keys, direction, spans, moved):
    result = list(source)
    for packet in moved:
        first, last = spans[packet]
        classes = defaultdict(list)
        for i in range(first, last):
            classes[keys[i]].append(i)
        for indexes in classes.values():
            values = sorted(source[i] for i in indexes)
            targets = sorted(indexes, key=lambda i: (direction[i], i))
            for i, value in zip(targets, values, strict=True):
                result[i] = value
    return tuple(result)


def packet_moments(original, encoded, spans):
    stats = []
    for lo, hi in spans:
        pairs = [(value-code, code) for value, code in zip(original[lo:hi], encoded[lo:hi], strict=True)]
        stats.append((sum(error*error for error, _ in pairs), sum(error*code for error, code in pairs)))
    return stats


def controls():
    source = (3, 5, 6, 8, 2, 4)
    keys = (4, 4, 7, 7, 3, 3)
    spans = ((0, 4), (4, 6))
    relocated = rearranged(source, keys, (1., 0., 0., 1., 1., 0.), spans, (0,))
    assert relocated == (5, 3, 6, 8, 2, 4)
    assert packet_moments(source, keys, spans) == packet_moments(relocated, keys, spans)
    return 2
