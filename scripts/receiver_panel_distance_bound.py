"""Co-occurrence lower bound on packing structural receiver demands."""

from collections import Counter
from itertools import combinations
from random import Random

from receiver_panel_support import bit_union, exact_cover, lower_count, panels


def ceil_ratio(value, denominator):
    return -(-value // denominator)


def nearest_distance_sum(bits, width):
    """Sum per-lane smallest possible peer dissimilarity within one panel."""
    counts = Counter(bits)
    if len(bits) % width:
        counts[0] += -len(bits) % width
    total = 0
    for signature, multiplicity in counts.items():
        missing = max(0, width - multiplicity)
        if not missing:
            continue
        by_distance = Counter()
        for other, count in counts.items():
            if other != signature:
                by_distance[(other ^ signature).bit_count()] += count
        taken = 0
        local = 0
        for distance, available in sorted(by_distance.items()):
            want = min(missing - taken, available)
            taken += want
            local += want * distance
            if taken == missing:
                break
        assert taken == missing
        total += multiplicity * local
    return total


def joint_lower_count(bits, width):
    if width == 1:
        return sum(mask.bit_count() for mask in bits)
    mass = sum(mask.bit_count() for mask in bits)
    nearest = nearest_distance_sum(bits, width)
    return ceil_ratio(2 * (width - 1) * mass + nearest, 2 * width * (width - 1))


def evaluate_group(bits):
    n = len(bits)
    used = sum(mask.bit_count() for mask in bits)
    overlap = sum((a ^ b).bit_count() for a, b in combinations(bits, 2))
    imbalance = n * bit_union(bits).bit_count() - used
    assert imbalance <= overlap <= (n - 1) * imbalance
    if n == 2:
        assert imbalance == overlap


def pack_count(bits, width):
    return sum(bit_union(group).bit_count() for group in panels(bits, width))


def controls():
    checked = tighter = exact = 0
    rng = Random(20261217)
    for width in (2, 3, 4):
        for _ in range(600):
            n = rng.randrange(width, 10)
            max_bit = rng.choice((3, 4, 6))
            masks = tuple(rng.randrange(1 << max_bit) for _ in range(n))
            for group in panels(masks + (0,) * (-n % width), width):
                evaluate_group(group)
            floor = joint_lower_count(masks, width)
            assert floor <= exact_cover(masks, width) <= pack_count(masks, width)
            checked += 1
            tighter += floor > lower_count(masks, width)
            exact += floor == exact_cover(masks, width)
    witness = (7, 1, 2, 4)
    assert lower_count(witness, 2) == 3
    assert joint_lower_count(witness, 2) == exact_cover(witness, 2) == 5
    return dict(checked=checked, tighter=tighter, exact=exact)
