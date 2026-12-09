"""Finite input fixtures and explicit fragment packing, no device execution."""

from fractions import Fraction
from itertools import combinations
import numpy as np


PATTERNS = tuple(combinations(range(4), 2))


def pair(values):
    words = np.asarray(values, dtype=np.float16).view(np.uint16)
    return int(words[0]) | (int(words[1]) << 16)


def pack_case(a, b, c, pattern, poison):
    """One common ordered product list, two matrix encodings, PTX fragments."""
    a, b, c = np.asarray(a, dtype=np.float16), np.asarray(b, dtype=np.float16), np.asarray(c, dtype=np.float32)
    if a.shape != (16, 8) or b.shape != (8, 8) or c.shape != (16, 8) or pattern not in PATTERNS:
        raise ValueError("finite 16x8, 8x8 and 16x8 matrices with a valid 2:4 pattern required")
    if not all(np.isfinite(value).all() for value in (a, b, c)) or not np.isfinite(np.float16(poison)):
        raise ValueError("nonfinite fixtures are outside this comparison")
    expanded_a = np.zeros((16, 16), dtype=np.float16)
    expanded_b = np.full((16, 8), poison, dtype=np.float16)
    selected = np.asarray([4 * block + index for block in range(4) for index in pattern])
    expanded_a[:, selected] = a
    expanded_b[selected] = b
    patterns = np.broadcast_to(np.asarray(pattern), (16, 4, 2))
    return pack_general(a, b, c, expanded_a, expanded_b, patterns)


def pack_general(a, b, c, expanded_a, expanded_b, patterns):
    """Explicit fragments; compact B is a separate row-oracle fixture if needed.

    patterns[row,quad] contains that row/quad's two retained indices. Sparse
    metadata has four nibbles for row groupID and four for groupID+8.
    """
    if patterns.shape != (16, 4, 2) or any(tuple(pair) not in PATTERNS for pair in patterns.reshape(-1, 2)):
        raise ValueError("four valid 2:4 pairs per row required")
    words = np.zeros(448, dtype=np.uint32)
    for lane in range(32):
        row, offset = lane // 4, 2 * (lane % 4)
        words[2 * lane:2 * lane + 2] = [pair(a[row, offset:offset + 2]), pair(a[row + 8, offset:offset + 2])]
        words[64 + lane] = pair(b[offset:offset + 2, row])
        words[96 + 4 * lane:100 + 4 * lane] = [
            pair(expanded_a[row, offset:offset + 2]), pair(expanded_a[row + 8, offset:offset + 2]),
            pair(expanded_a[row, offset + 8:offset + 10]), pair(expanded_a[row + 8, offset + 8:offset + 10])]
        words[224 + 2 * lane:226 + 2 * lane] = [
            pair(expanded_b[offset:offset + 2, row]), pair(expanded_b[offset + 8:offset + 10, row])]
        words[288 + 4 * lane:292 + 4 * lane] = c[[row, row, row + 8, row + 8],
                                               [offset, offset + 1, offset, offset + 1]].view(np.uint32)
        selectors = np.concatenate((patterns[row], patterns[row + 8]))
        words[416 + lane] = sum((int(i) | (int(j) << 2)) << (4 * digit)
                                for digit, (i, j) in enumerate(selectors))
    return words


def output_matrix(fragment):
    result = np.empty((16, 8), dtype=np.float32)
    for lane in range(32):
        row, column = lane // 4, 2 * (lane % 4)
        result[[row, row, row + 8, row + 8], [column, column + 1, column, column + 1]] = fragment[lane]
    return result


def base_cases():
    rng = np.random.default_rng(247030)
    for index in range(4):
        a = rng.integers(-4, 5, (16, 8)).astype(np.float16)
        b = rng.integers(-4, 5, (8, 8)).astype(np.float16)
        c = rng.integers(-16, 17, (16, 8)).astype(np.float32)
        yield dict(kind='integer_layout', index=index), a, b, c
    maximum = Fraction(2047, 1024)
    for changed in (False, True):
        vector = [maximum] * 8
        if changed:
            vector[-1] = Fraction(2046, 1024)
        subtotal = sum(value * maximum for value in vector)
        anchor = 1 + (-subtotal) % Fraction(1, 2**18)
        for offset in ((Fraction(0), Fraction(-1, 2**21)) if changed else (Fraction(0),)):
            a = np.broadcast_to(np.asarray(list(map(float, vector)), dtype=np.float16), (16, 8)).copy()
            b = np.full((8, 8), float(maximum), dtype=np.float16)
            c = np.full((16, 8), float(anchor + offset), dtype=np.float32)
            yield dict(kind='carry_separator', changed=changed, c_offset=str(offset),
                       exact_subtotal=str(subtotal), exact_c=str(anchor + offset)), a, b, c
    positions = tuple(combinations(range(8), 3))
    for index, (i, j, k) in enumerate(positions):
        terms = np.zeros(8, dtype=np.float16)
        terms[i], terms[j], terms[k] = 1024, 2.**-14, -1024
        a = np.ones((16, 8), dtype=np.float16)
        b = np.broadcast_to(terms[:, None], (8, 8)).copy()
        c = np.full((16, 8), (0., 1., -1.)[index % 3], dtype=np.float32)
        yield dict(kind='cancellation', index=index, positions=[i, j, k]), a, b, c
    for index in range(48):
        def finite_half(shape):
            signs = rng.integers(0, 2, shape, dtype=np.uint16) << 15
            exponents = rng.integers(1, 30, shape, dtype=np.uint16) << 10
            fraction = rng.integers(0, 1024, shape, dtype=np.uint16)
            return (signs | exponents | fraction).view(np.float16)
        a, b = finite_half((16, 8)), finite_half((8, 8))
        c = np.ldexp(rng.normal(size=(16, 8)), rng.integers(-28, 29, (16, 8))).astype(np.float32)
        yield dict(kind='finite_exponents', index=index), a, b, c


def fixtures():
    words, records = [], []
    for base_id, (metadata, a, b, c) in enumerate(base_cases()):
        for pattern_id, pattern in enumerate(PATTERNS):
            for poison in (0., 32768.):
                records.append(dict(base_id=base_id, pattern_id=pattern_id, pattern=pattern,
                                    poison=poison, **metadata))
                words.append(pack_case(a, b, c, pattern, poison))
    return np.stack(words), records


def integer_contract_fixtures():
    """Prespecified exact witnesses at one FP32 retirement boundary.

    Paths are compact dense, zero-expanded dense and sparse. Expected values
    follow the already established eight-product T-FDPA model; test its sparse
    extension without tuning an acceptance tolerance after device observation.
    """
    boundary = 2**24
    specifications = [
        ('int8_maximum', [127.] * 8, [127.] * 8, 0., [8 * 127**2] * 3),
        ('exact_first_retirement', [127.] * 8, [127.] * 8,
         boundary - 4 * 127**2, [boundary + 4 * 127**2] * 3),
        ('unit_increment_lost', [1.] * 8, [1., 0., 0., 0., 1., 0., 0., 0.],
         boundary, [boundary + 2, boundary, boundary + 2]),
        ('all_unit_products_swallowed', [1.] * 8, [1., 0., 0., 0., 1., 0., 0., 0.],
         2 * boundary, [2 * boundary] * 3),
        ('negative_increment_lost', [1.] * 8, [-1., 0., 0., 0., -1., 0., 0., 0.],
         -boundary, [-boundary - 2, -boundary, -boundary - 2]),
        ('zero_total_but_different_retirement', [1.] * 8, [1., 0., 0., 0., -1., 0., 0., 0.],
         boundary, [boundary, boundary - 1, boundary]),
        ('three_product_cancellation', [1.] * 8, [1024., 2.**-14, 0., 0., -1024., 0., 0., 0.],
         0., [2.**-14, 0., 2.**-14]),
    ]
    words, records = [], []
    for base_id, (label, av, bv, cv, expected) in enumerate(specifications):
        a = np.broadcast_to(np.asarray(av, dtype=np.float16), (16, 8)).copy()
        b = np.broadcast_to(np.asarray(bv, dtype=np.float16)[:, None], (8, 8)).copy()
        c = np.full((16, 8), cv, dtype=np.float32)
        for pattern_id, pattern in enumerate(PATTERNS):
            for poison in (0., 32768.):
                records.append(dict(kind='retirement_contract', base_id=base_id, label=label,
                                    pattern_id=pattern_id, pattern=pattern, poison=poison,
                                    expected_path_values=expected))
                words.append(pack_case(a, b, c, pattern, poison))
    return np.stack(words), records
