"""Independent integer-dyadic oracle; imports no producer or NumPy code."""


def units(word):
    """Finite binary32 word as an exact integer times 2**-149."""
    exponent, fraction = (word >> 23) & 255, word & 0x7FFFFF
    if exponent == 255:
        raise ValueError("finite oracle word required")
    value = fraction if exponent == 0 else (fraction | (1 << 23)) << (exponent - 1)
    return -value if word >> 31 else value


def rounded(integer, power, *, precision=24, upward=False):
    """Round integer*2**power to binary32/BF16 using integer arithmetic."""
    if precision not in (8, 24) or (upward and integer < 0):
        raise ValueError("valid format and nonnegative upward operand required")
    sign = int(integer < 0)
    value = abs(integer)
    if value == 0:
        return 0
    top = value.bit_length() - 1 + power
    quantum = max(top - precision + 1, -126 - precision + 1)
    shift = quantum - power
    if shift > 0:
        significand, remainder = divmod(value, 1 << shift)
        increment = bool(remainder) if upward else (
            remainder * 2 > 1 << shift
            or (remainder * 2 == 1 << shift and significand & 1))
        significand += int(increment)
    else:
        significand = value << (-shift)
    if significand >= 1 << precision:
        significand >>= 1
        quantum += 1
    if significand < 1 << (precision - 1):
        return (sign << (precision + 7)) | significand
    exponent = quantum + precision - 1 + 127
    if exponent >= 255:
        return (sign << (precision + 7)) | (255 << (precision - 1))
    return ((sign << (precision + 7)) | (exponent << (precision - 1))
            | (significand - (1 << (precision - 1))))


def add(left, right):
    return rounded(units(left) + units(right), -149)


def product(left, right):
    return rounded(units(left) * units(right), -298)


def bf16(word):
    result = rounded(units(word), -149, precision=8) << 16
    if result & 0x7FFFFFFF == 0:
        return 0
    units(result)  # Reject a finite-input conversion overflow.
    return result


def upper_add(left, right):
    return rounded(units(left) + units(right), -149, upward=True)


def upper_product(left, right):
    return rounded(units(left) * units(right), -298, upward=True)


def upper_tree(words):
    values = list(words)
    if not values:
        raise ValueError("nonempty oracle tree required")
    values.extend([0] * ((1 << (len(values) - 1).bit_length()) - len(values)))
    while len(values) > 1:
        values = [upper_add(a, b) for a, b in zip(values[::2], values[1::2], strict=True)]
    return values[0]


def upper_root(word):
    target = units(word) << 149
    if target < 0:
        raise ValueError("nonnegative oracle root required")
    low, high = 0, 0x7F7FFFFF
    while low < high:
        mid = (low + high) // 2
        if units(mid) ** 2 >= target:
            high = mid
        else:
            low = mid + 1
    return low


def native_dot(left, right):
    """Independent replay of both physical-K128 reduction graphs."""
    if len(left) != len(right) or not left or len(left) % 128:
        raise ValueError("padded nonempty K128 oracle inputs required")
    h, c, products = 0, 0, []
    for start in range(0, len(left), 128):
        row = []
        for a, b in zip(left[start:start + 128], right[start:start + 128], strict=True):
            value = product(a, b)
            exact = units(a) * units(b)
            if exact and ((value & 0x7FFFFFFF) < 0x00800000
                          or units(value) << 149 != exact):
                raise ValueError("inexact or nonnormal oracle product")
            row.append(value)
        products.extend(row)
        ordered = 0
        for value in row:
            ordered = add(ordered, value)
            units(ordered)
        chains = [0] * 4
        for index, value in enumerate(row):
            lane = index % 4
            chains[lane] = add(chains[lane], value)
            units(chains[lane])
        merged = 0
        for value in chains:
            merged = add(merged, value)
            units(merged)
        h, c = add(h, ordered), add(c, merged)
        units(h)
        units(c)
    return h, c, products


def header(maximum, bits):
    if maximum < 0 or bits not in (4, 8):
        raise ValueError("nonnegative exact maximum and INT4/8 oracle required")
    if maximum == 0:
        return -32768
    limit = (1 << (bits - 1)) - 1
    exponent = maximum.bit_length() - 149 - bits + 1
    if exponent + 149 < 0:
        raise ValueError("BF16-source step domain required")
    while maximum > limit << (exponent + 149):
        exponent += 1
    while exponent + 148 >= 0 and maximum <= limit << (exponent + 148):
        exponent -= 1
    return exponent


def code(word, exponent, bits):
    value = units(word)
    if exponent == -32768:
        if value:
            raise ValueError("nonzero oracle row with zero header")
        return 0
    if exponent + 149 < 0:
        raise ValueError("BF16-source step domain required")
    scale = 1 << (exponent + 149)
    quotient, remainder = divmod(abs(value), scale)
    quotient += int(remainder * 2 > scale or (remainder * 2 == scale and quotient & 1))
    limit = (1 << (bits - 1)) - 1
    return (-1 if value < 0 else 1) * min(quotient, limit)


def encode(words, bits):
    exponent = header(max(abs(units(word)) for word in words), bits)
    codes = [code(word, exponent, bits) for word in words]
    reconstructed = [rounded(value, 0 if exponent == -32768 else exponent) for value in codes]
    if any(bf16(value) != value for value in reconstructed):
        raise ValueError("oracle finite BF16 reconstruction required")
    return codes, exponent, reconstructed


def observer(maximum_word, *, state=0x3F800000, mode=0,
             lower=0x3F000000, upper=0x40000000):
    half_state = rounded(units(state), -150)
    half_maximum = rounded(units(maximum_word), -150)
    updated = bf16(add(half_state, half_maximum))
    value = units(updated)
    next_mode = 1 if value >= units(upper) else (0 if value <= units(lower) else mode)
    return updated, next_mode
