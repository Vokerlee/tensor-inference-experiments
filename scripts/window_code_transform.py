"""Direct-window quantization with shared exact integer transform coordinates.

Inputs and weights are independent arguments. All transforms use Python
integers. A code is rounded only at the input of the specified direct window.
"""
from itertools import product

from conv_budgeted_issues import AT, BT, G2, matrix_transform


OUTPUTS = tuple(product(range(2), repeat=2))
TAPS = tuple(product(range(3), repeat=2))
PLANES = tuple(product(range(4), repeat=2))
WINDOW = {o: tuple((o[0] + i, o[1] + j) for i, j in TAPS) for o in OUTPUTS}
COVER = {p: tuple(o for o in OUTPUTS if p in WINDOW[o]) for p in PLANES}


def ceiling_exponent(peak, limit):
    """Smallest nonnegative shift covering the integer source lattice."""
    assert peak >= 0 and limit > 0
    return ((peak + limit - 1) // limit - 1).bit_length() if peak else 0


def rounded(value, exponent):
    size = 1 << exponent
    base, rem = divmod(abs(value), size)
    base += 2 * rem > size or (2 * rem == size and base % 2)
    return -base if value < 0 else base


def observe(source, width):
    limit = (1 << (width - 1)) - 1
    peaks = {p: max(map(abs, source[p])) for p in PLANES}
    return {o: ceiling_exponent(max(peaks[p] for p in WINDOW[o]), limit)
            for o in OUTPUTS}


def schedule(labels, width):
    """Build the support from the four labels, before accessing channel data."""
    result = {}
    for p in PLANES:
        minimum = min(labels[o] for o in COVER[p])
        for o in COVER[p]:
            e = labels[o]
            if e - minimum < width:
                result.setdefault((p, e), []).append(o)
    return result


def weight_grid(bank):
    planes = {p: [] for p in PLANES}
    for filter_row in bank:
        grid = matrix_transform(G2, [filter_row[j:j + 3] for j in (0, 3, 6)])
        for p in PLANES:
            planes[p].append(grid[p[0]][p[1]])
    return planes


def linear_sum(terms):
    (left, a), (right, b) = terms
    return [left * x + right * y for x, y in zip(a, b, strict=True)]


def prepare(source, plan, horizontal_first):
    """Evaluate only the live nodes of one of two separable transform orders."""
    coded, intermediate, planes = {}, {}, {}

    def axis(p):
        return p if horizontal_first else p[::-1]

    def pixels(i, j, e):
        key = axis((i, j)), e
        if key not in plan:
            assert not any(rounded(value, e) for value in source[key[0]])
            return [0] * len(source[key[0]])
        if key not in coded:
            coded[key] = [rounded(value, e) for value in source[key[0]]]
        return coded[key]

    def row(i, t, e):
        key = i, t, e
        if key not in intermediate:
            intermediate[key] = linear_sum([(coef, pixels(i, j, e))
                                            for j, coef in enumerate(BT[t]) if coef])
        return intermediate[key]

    for p, e in plan:
        s, t = axis(p)
        planes[p, e] = linear_sum([(coef, row(i, t, e))
                                   for i, coef in enumerate(BT[s]) if coef])
    assert len(coded) == len(plan)
    return planes, len(intermediate) + len(planes)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def issue(row, banks):
    """Exact 8-bit execution, with signed radix-128 replay only on overflow."""
    if all(-128 <= x <= 127 for x in row):
        return [dot(row, bank) for bank in banks], 1
    high = [(x + 64) // 128 for x in row]
    main = [x - 128 * y for x, y in zip(row, high, strict=True)]
    assert all(-128 <= x <= 127 for x in main + high)
    return [dot(main, bank) + 128 * dot(high, bank) for bank in banks], 2


def transform(source, banks, labels, width):
    plan = schedule(labels, width)
    planes, first = prepare(source, plan, True)
    alternate, second = prepare(source, plan, False)
    assert planes == alternate
    n = len(banks)
    sums = {o: [0] * n for o in OUTPUTS}
    peak = tickets = accumulator = 0
    signed_width = 1
    for (p, e), targets in plan.items():
        i, j = p
        row = planes[p, e]
        peak = max(peak, max(map(abs, row)))
        signed_width = max(signed_width, max((x if x >= 0 else ~x).bit_length() + 1 for x in row))
        result, cost = issue(row, [bank[p] for bank in banks])
        tickets += cost
        for o in targets:
            sign = AT[o[0]][i] * AT[o[1]][j]
            assert sign in (-1, 1)
            for out in range(n):
                sums[o][out] += sign * result[out]
                accumulator = max(accumulator, abs(sums[o][out]))
    assert all(y % 4 == 0 for row in sums.values() for y in row)
    outputs = {o: [y // 4 for y in row] for o, row in sums.items()}
    active = sum(map(len, plan.values()))
    costs = dict(products=len(plan), int8_issues=tickets, input_adds=min(first, second),
                 direct_live=active, inverse_terms=active, max_transformed=peak,
                 transformed_bits=signed_width, max_inverse=accumulator)
    return outputs, costs


def direct(source, filters, labels):
    """A separate spatial calculation without any transform matrices."""
    result = {}
    nonzero = 0
    for o in OUTPUTS:
        rows = [[rounded(x, labels[o]) for x in source[p]] for p in WINDOW[o]]
        nonzero += sum(any(row) for row in rows)
        result[o] = [sum(x * taps[k] for k, row in enumerate(rows)
                         for x, taps in zip(row, bank, strict=True)) for bank in filters]
    return result, nonzero
