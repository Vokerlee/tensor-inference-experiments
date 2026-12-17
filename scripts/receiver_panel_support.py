"""Dense output-panel cost for heterogeneous vector-consumer demands."""

from functools import lru_cache
from itertools import combinations, product


INVERSE = ((1, 1, 1, 0), (0, 1, -1, -1))
FORMS = ((1, 0), (0, 1), (-1, 1))
LEFT = 1
RIGHT = 2
DIFFERENCE = 4
COMMON = sum(1 << (4 * row + 1) for row in range(4))
PLANES = (1 << 16) - 1


def support(row, form):
    left, right = form
    flags = 0
    for y, x in product(range(4), repeat=2):
        if INVERSE[row][y] * (left * INVERSE[0][x] + right * INVERSE[1][x]):
            flags |= 1 << (4 * y + x)
    return flags


SUPPORT = tuple(tuple(support(row, form) for form in FORMS) for row in range(2))


def contrast_readout(left, right):
    if left and right:
        return DIFFERENCE
    return (LEFT if left else 0) | (RIGHT if right else 0)


def demand(signs, sibling=0):
    """Two per-row query-bit masks, including native spatial siblings."""
    assert len(signs) == 4 and 0 <= sibling < 16
    return tuple(contrast_readout(signs[2 * row], signs[2 * row + 1]) | (sibling >> (2 * row) & 3)
                 for row in range(2))


def winograd_bits(readouts):
    return bit_union(SUPPORT[row][index] for row in range(2) for index in range(3)
                     if readouts[row] & (1 << index))


def bit_union(values):
    result = 0
    for value in values:
        result |= value
    return result


def direct_rank(readouts):
    """Minimum shared spatial directions per row in the {L,R,R-L} menu."""
    return sum(min(2, row.bit_count()) for row in readouts)


def panels(order, width):
    assert width > 0
    return [order[start:start + width] for start in range(0, len(order), width)]


def costs(readouts, order, width, channels, k_width):
    """Price dense issues with the same exact linear demands in both bases."""
    wino = direct = 0
    for panel in panels(order, width):
        active = tuple(bit_union(readouts[lane][row] for lane in panel) for row in range(2))
        wino += winograd_bits(active).bit_count()
        direct += direct_rank(active)
    return dict(winograd_planes=wino, im2col_vectors=direct,
                winograd_issues=wino * -(-channels // k_width),
                im2col_issues=direct * -(-9 * channels // k_width))


def lower_count(bits, width):
    """Per-plane occupancy relaxation; planes may require incompatible groups."""
    return sum(-(-sum((value >> plane) & 1 for value in bits) // width) for plane in range(16))


def exact_cover(bits, width):
    """Exact minimal union cost for small lanes with zero-demand padding."""
    if len(bits) % width:
        bits += (0,) * (-len(bits) % width)
    assert len(bits) <= 12

    @lru_cache(maxsize=None)
    def remaining(todo):
        if not todo:
            return 0
        lead, *others = todo
        best = None
        for tail in combinations(others, width - 1):
            flags = bit_union(bits[index] for index in (lead, *tail))
            candidate = flags.bit_count() + remaining(tuple(i for i in others if i not in tail))
            best = candidate if best is None else min(best, candidate)
        return best

    return remaining(tuple(range(len(bits))))


def layout(readouts_by_tile):
    """One deterministic channel permutation across all tiles, without a quality claim."""
    count = len(readouts_by_tile[0])
    signatures = tuple(zip(*readouts_by_tile, strict=True))
    for_tile = [tuple(winograd_bits(mask) for mask in group) for group in signatures]
    return tuple(sorted(range(count), key=lambda lane: (bit_union(for_tile[lane]), for_tile[lane], lane)))


def projected_scalar(values, bias, readouts):
    result = []
    for row in range(2):
        for index, (left, right) in enumerate(FORMS):
            if readouts[row] & (1 << index):
                value = (left + right) * bias
                for a, b in product(range(4), repeat=2):
                    coefficient = INVERSE[row][a] * (left * INVERSE[0][b] + right * INVERSE[1][b])
                    if coefficient:
                        value += coefficient * values[4 * a + b]
                result.append(value)
    return tuple(result)


def controls():
    checked = 0
    for signs, sibling in product(product((False, True), repeat=4), range(16)):
        chosen = demand(signs, sibling)
        for basis in range(16):
            values = tuple(int(i == basis) for i in range(16))
            needed = winograd_bits(chosen)
            pruned = tuple(value if needed & (1 << index) else 0 for index, value in enumerate(values))
            assert projected_scalar(pruned, 3, chosen) == projected_scalar(values, 3, chosen)
            checked += 1
    assert winograd_bits((DIFFERENCE, DIFFERENCE)).bit_count() == 12
    assert winograd_bits((LEFT | DIFFERENCE, DIFFERENCE)).bit_count() == 15
    assert winograd_bits((LEFT | DIFFERENCE, LEFT | DIFFERENCE)).bit_count() == 16
    assert direct_rank((LEFT | RIGHT | DIFFERENCE, DIFFERENCE)) == 3
    witness = (7, 1, 2, 4)
    assert lower_count(witness, 2) == 3 and exact_cover(witness, 2) == 5
    return dict(basis_checks=checked, witness=dict(lanes=witness, width=2, floor=3, exact=5))
