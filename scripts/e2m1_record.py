"""Exact fixed-record storage of E2M1 digits and four finite E8M0 scales."""
from itertools import product


# At every level emit low bits, pair the remaining ranks at the next level.
BITS = (18, 14, 15, 10)
SCALE_CODES = 255
CORE_HEADERS = 15 * (SCALE_CODES - 1) + 1
SINGLE_DIGITS = 15
ZERO = 7


def ranges():
    """Each limit is strict. No rank computation needs more than 32 bits."""
    rates = [SINGLE_DIGITS**8]
    for width in BITS:
        assert rates[-1] <= 2**32
        carry_count = (rates[-1] + (1 << width) - 1) >> width
        rates.append(carry_count**2)
    assert sum(width * (16 >> i) for i, width in enumerate(BITS)) == 480
    return tuple(rates)


RANGES = ranges()
ROOTS = 2**32 // RANGES[-1]
ESCAPE = CORE_HEADERS


def header(scales):
    """Minimum plus a non-full mask of blocks one exponent above it."""
    assert len(scales) == 4 and 0 <= min(scales) <= max(scales) < SCALE_CODES
    low = min(scales)
    if max(scales) - low > 1:
        return None
    mask = sum((x - low) << i for i, x in enumerate(scales))
    return 15 * low + mask


def scale_tuple(identifier):
    assert 0 <= identifier < CORE_HEADERS
    low, mask = divmod(identifier, 15)
    return tuple(low + ((mask >> i) & 1) for i in range(4))


def rank(values, radix):
    number = 0
    for value in values:
        assert 0 <= value < radix
        number = number * radix + value
    return number


def unrank(number, radix, length):
    digits = []
    for _ in range(length):
        number, digit = divmod(number, radix)
        digits.append(digit)
    assert number == 0
    return tuple(reversed(digits))


def encode(scales, digits, *, fixed=False):
    """Return bit fields, with the optional side field last. No alignment."""
    assert len(digits) == 128
    nodes = [rank(digits[i:i + 8], 15) for i in range(0, 128, 8)]
    fields = []
    for width, bound in zip(BITS, RANGES):
        radix = (bound + (1 << width) - 1) >> width
        fields.extend((node & ((1 << width) - 1), width) for node in nodes)
        nodes = [(left >> width) * radix + (right >> width)
                 for left, right in zip(nodes[::2], nodes[1::2])]
    identifier = header(scales)
    side = []
    if fixed or identifier is None:
        width = 21 if fixed else 27
        high, low = divmod(rank(scales, SCALE_CODES), 1 << width)
        identifier = high if fixed else ESCAPE + high
        side.append((low, width))
    assert 0 <= identifier < ROOTS and len(nodes) == 1
    fields.append((identifier * RANGES[-1] + nodes[0], 32))
    assert len(fields) == 31
    return fields + side


def decode(fields, *, fixed=False):
    assert all(0 <= value < 1 << width for value, width in fields)
    identifier, node = divmod(fields[30][0], RANGES[-1])
    if fixed or identifier >= ESCAPE:
        low, width = fields[31]
        assert width == (21 if fixed else 27)
        high = identifier if fixed else identifier - ESCAPE
        scales = unrank((high << width) | low, SCALE_CODES, 4)
    else:
        assert len(fields) == 31
        scales = scale_tuple(identifier)
    nodes = [node]
    offset = 30
    for width, bound in reversed(list(zip(BITS, RANGES))):
        radix = (bound + (1 << width) - 1) >> width
        carries = [v for node in nodes for v in divmod(node, radix)]
        offset -= len(carries)
        nodes = [(carry << width) | fields[offset + i][0]
                 for i, carry in enumerate(carries)]
        assert max(nodes) < bound
    assert offset == 0
    return scales, tuple(v for node in nodes for v in unrank(node, 15, 8))


def boundary():
    """Check capacities, including the converse for distinct BF16 values."""
    # A canonical block uses 4 or 6 in magnitude at least once.
    # Exponents -127 through 125 include exact BF16 subnormals.
    scales = 253
    canonical = (15**32 - 11**32)**4
    adjacent = 1 + 15 * (scales - 1)
    span_two = adjacent + (scales - 2) * (3**4 - 2 * 2**4 + 1)
    assert 2**511 < adjacent * canonical
    assert CORE_HEADERS * 15**128 <= 2**512
    assert span_two * canonical > 2**512
    assert scales**4 * canonical > 2**532
    assert scales * (16**32 - 12**32)**4 > 2**512
    assert ROOTS * 2**21 >= SCALE_CODES**4
    assert (ROOTS - CORE_HEADERS) * 2**27 >= SCALE_CODES**4
    seen = {header(tuple(m + x for x in offsets))
            for m in range(254) for offsets in product(range(2), repeat=4)}
    assert seen == set(range(CORE_HEADERS))
    for code in seen:
        scales = scale_tuple(code)
        assert header(scales) == code
        digits = (14,) * 128
        assert decode(encode(scales, digits)) == (scales, digits)
    for scales in product((0, 1, 253, 254), repeat=4):
        for value in (0, ZERO, 14):
            digits = (value,) * 128
            for fixed in (False, True):
                fields = encode(scales, digits, fixed=fixed)
                assert decode(fields, fixed=fixed) == (scales, digits)
    return {"node_bounds": RANGES, "root_states": ROOTS,
            "adjacent_headers": CORE_HEADERS, "exception_headers": ROOTS - CORE_HEADERS,
            "arbitrary_optimum": 533, "adjacent_optimum": 512}
