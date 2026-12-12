"""Exact nonnegative binary32 upward bounds; gradual underflow is explicit.

This software arithmetic reference is independent of host floating arithmetic.
It does not establish a native accelerator or custom-accumulator contract.
"""

from math import isqrt


INF = 0x7F800000
TWO = 0x40000000
GAMMA = 0x37800000  # 2**-16
EDGE_WORDS = (0, 1, 2, 3, 0x007FFFFE, 0x007FFFFF, 0x00800000, 0x00800001,
              0x3F000000, 0x3F800000, 0x3FC00000, TWO, 0x7EFFFFFF,
              0x7F000000, 0x7F7FFFFE, 0x7F7FFFFF)


def require_word(word, *, infinity=False):
    if type(word) is not int or word < 0 or word > (INF if infinity else INF - 1):
        raise ValueError("nonnegative finite binary32 word required")


def units149(word):
    require_word(word)
    exponent, fraction = word >> 23, word & 0x7FFFFF
    return ((1 << 23) | fraction) << (exponent - 1) if exponent else fraction


def upward298(value):
    """Least binary32 upper bound of a nonnegative integer times 2**-298."""
    if type(value) is not int or value < 0:
        raise ValueError("nonnegative exact integer required")
    if not value:
        return 0
    shift = max(149, value.bit_length() - 24)
    rounded = ((value + (1 << shift) - 1) >> shift) << shift
    if rounded < 1 << 172:
        return rounded >> 149
    bits = rounded.bit_length()
    exponent = bits - 172
    if exponent >= 255:
        return INF
    fraction = (rounded >> (bits - 24)) - (1 << 23)
    return (exponent << 23) | fraction


def ratio_word(numerator, denominator=1):
    if type(numerator) is not int or type(denominator) is not int or numerator < 0 or denominator < 1:
        raise ValueError("nonnegative integer ratio required")
    fine = ((numerator << 298) + denominator - 1) // denominator
    return upward298(fine)


def root_word(numerator, denominator=1):
    if type(numerator) is not int or type(denominator) is not int or numerator < 0 or denominator < 1:
        raise ValueError("nonnegative exact square-root input required")
    scaled = numerator << 298
    root = isqrt(scaled // denominator)
    root += root * root * denominator < scaled
    # Ceil first to the 2**-149 grid, then to its nested binary32 grid.
    return upward298(root << 149)


def operation(kind, left, right):
    require_word(left, infinity=True)
    require_word(right, infinity=True)
    if kind not in ("add", "multiply"):
        raise ValueError("unknown upward operation")
    if kind == "multiply" and ((left == 0 and right == INF) or (right == 0 and left == INF)):
        raise ValueError("zero times infinity is outside this interface")
    if left == INF or right == INF:
        return INF
    a, b = units149(left), units149(right)
    return upward298((a + b) << 149 if kind == "add" else a * b)


def multiply(left, right):
    return operation("multiply", left, right)


def profile(words):
    if not words:
        raise ValueError("nonempty source required")
    values = [units149(word) for word in words]
    return [ratio_word(sum(values), 1 << 149), max(words),
            root_word(sum(value * value for value in values), 1 << 298)]


def ratio_cell(numerator, denominator):
    if numerator <= 0 or denominator <= 0:
        raise ValueError("positive shape coordinates required")
    def covered(level):
        return (numerator <= denominator << level) if level >= 0 else (numerator << -level <= denominator)
    level = 0
    while not covered(level):
        level += 1
    while covered(level - 1):
        level -= 1
    return level


def envelope(coefficients, profiles):
    if len(coefficients) != 3 or not profiles:
        raise ValueError("three coefficients and a nonempty profile bank required")
    for value in coefficients:
        require_word(value)
    buckets, individuals = {}, []
    for index, item in enumerate(profiles):
        if len(item) != 3:
            raise ValueError("three finite profile coordinates required")
        for value in item:
            require_word(value)
        if any(value == 0 for value in item) and any(value != 0 for value in item):
            raise ValueError("zero profile coordinates must be jointly zero")
        products = [multiply(a, b) for a, b in zip(coefficients, item)]
        individuals.append(dict(profile=item, products=products, minimum=min(products)))
        if item[0]:
            d, m, q = map(units149, item)
            cell = ratio_cell(d, m), ratio_cell(d, q)
            buckets.setdefault(cell, []).append(index)
    groups = []
    for cell, members in sorted(buckets.items()):
        maximum = [max(profiles[index][coordinate] for index in members) for coordinate in range(3)]
        products = [multiply(a, b) for a, b in zip(coefficients, maximum)]
        groups.append(dict(cell=list(cell), members=members, maxima=maximum,
                           products=products, minimum=min(products)))
    t = max(item["minimum"] for item in individuals)
    grouped = max((item["minimum"] for item in groups), default=0)
    doubled = multiply(TWO, t)
    return dict(coefficients=coefficients, individuals=individuals, groups=groups,
                T=t, grouped=grouped, twice_T=doubled, headroom=doubled != INF,
                dyadic_bound=t <= grouped <= doubled)


def family(name):
    if name not in ("small-old", "small-new", "overflow"):
        raise ValueError("unknown fixed norm family")
    if name == "overflow":
        a = ratio_word(5 << 124)
        source = [a, a, a, 0]
        columns = [[ratio_word(1)] * 4,
                   [ratio_word(11, 8), ratio_word(11, 8), ratio_word(1, 4), 0]]
    else:
        source = [ratio_word(int(index < 4)) for index in range(64)]
        columns = [[ratio_word(1)] * 64,
                   [ratio_word(4 * int(index == 0 if name == "small-old" else index < 4))
                    for index in range(64)]]
    source_profile = profile(source)
    coefficients = [source_profile[1], source_profile[0], source_profile[2]]
    profiles = [profile(column) for column in columns]
    base = envelope(coefficients, profiles)
    early = envelope([multiply(GAMMA, value) for value in coefficients], profiles)
    late = dict(individuals=[multiply(GAMMA, item["minimum"]) for item in base["individuals"]],
                groups=[multiply(GAMMA, item["minimum"]) for item in base["groups"]],
                T=multiply(GAMMA, base["T"]), grouped=multiply(GAMMA, base["grouped"]))
    late["twice_T"] = multiply(TWO, late["T"])
    late["headroom"] = base["headroom"] and late["twice_T"] != INF
    late["factor_two"] = late["grouped"] <= late["twice_T"]
    actual = [sum(units149(x) * units149(w) for x, w in zip(source, column)) for column in columns]
    target = units149(GAMMA) * max(actual)
    safe = lambda word: word == INF or (units149(word) << 298) >= target
    return dict(name=name, source=source, columns=columns, profiles=profiles, gamma=GAMMA, eta=0,
                base=base, early=early, late=late, receiving_units298=[str(value) for value in actual],
                scaled_target_units447=str(target), late_safe=safe(late["grouped"]),
                early_safe=safe(early["grouped"]), bf16_entries=all(
                    word & 0xFFFF == 0 for vector in [source, *columns] for word in vector))
