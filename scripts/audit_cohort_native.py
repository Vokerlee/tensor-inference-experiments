"""Independent integer native audit; no candidate, float or Fraction imports."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(word):
    require(type(word) is int and 0 <= word < 0x7F800000, "Finite positive FP32 word required")
    field, fraction = divmod(word, 1 << 23)
    return (fraction if field == 0 else fraction + (1 << 23),
            max(field, 1) - 150)


def nearest(numerator, divisor):
    quotient, remainder = divmod(numerator, divisor)
    return quotient + int(2 * remainder > divisor or
                          (2 * remainder == divisor and quotient & 1))


def rounded(significand, exponent):
    require(significand >= 0, "Nonnegative exact dyadic required")
    if not significand:
        return 0
    leading = significand.bit_length() - 1 + exponent
    quantum = max(leading - 23, -149)
    shift = quantum - exponent
    value = nearest(significand, 1 << shift) if shift > 0 else significand << -shift
    if not value:
        return 0
    top = value.bit_length() - 1
    if top < 23:
        return value
    field = top + quantum + 127
    require(1 <= field < 255, "Outside the finite normal test domain")
    return (field << 23) + (value >> (top - 23)) - (1 << 23)


def added(left, right):
    a, ae = decode(left)
    b, be = decode(right)
    exponent = min(ae, be)
    return rounded((a << (ae - exponent)) + (b << (be - exponent)), exponent)


def reduction(words, split):
    partials, traces = [], []
    for start in range(0, len(words), split):
        accumulator = 0
        chain = [0]
        for word in words[start:start + split]:
            # Multiplication by the explicit exactly encoded RHS one.
            product = rounded(*decode(word))
            accumulator = added(accumulator, product)
            chain.append(accumulator)
        partials.append(accumulator)
        traces.append(chain)
    accumulator = 0
    merges = [0]
    for word in partials:
        accumulator = added(accumulator, word)
        merges.append(accumulator)
    return accumulator, dict(partials=traces, merges=merges)


def execution(record, words, split):
    expected, trace = reduction(words, split)
    require(record["split"] == split, "Wrong native K grouping")
    require(len(record["outputs"]) == 128 and
            all(word == expected for word in record["outputs"]), "Wrong native FP32 output vector")
    require(record["first_column_trace"] == trace, "Wrong first-column arithmetic trace")
    return expected


def audit_native(record):
    safe = record["safe"]
    require(len(safe) == 2 and all(type(bit) is int and bit in (0, 1) for bit in safe),
            "Invalid source flags")
    require(record["format"] in ("e4m3fn", "e5m2"), "Undeclared FP8 format")
    precision, bias = (4, 7) if record["format"] == "e4m3fn" else (3, 15)
    bf16 = [word for bit in safe for word in [0x3F80 + 1 - bit] + [0x3F80] * 127]
    require(record["lhs_bf16_words"] == bf16, "Source words do not match the fixed cell family")
    encoded, converted = [], []
    for word in bf16:
        fraction = nearest(((word & 127) << (precision - 1)), 128)
        encoded.append((bias << (precision - 1)) + fraction)
        converted.append(rounded((1 << (precision - 1)) + fraction, 1 - precision))
    require(record["fp8_words"] == encoded, "Wrong FP8 conversion")
    require(record["rhs_recipe"] == dict(shape=[256, 128], bf16_word=0x3F80,
            fp8_word=bias << (precision - 1), value="1"), "Wrong complete RHS recipe")
    words = [word << 16 for word in bf16]
    eligible = converted == words
    require(record["eligible"] is eligible, "Unsafe FP8 admission or missing safe action")
    reference = execution(record["baseline"], words, 128)
    adaptive = execution(record["adaptive"], converted if eligible else words, 256 if eligible else 128)
    forced = execution(record["forced_fp8"], converted, 256)
    target = rounded(32768 + 2 - sum(safe), -7)
    require(reference == target and adaptive == target, "Native programs are not bit-identical")
    require((forced == target) is eligible, "Missing real unsafe-conversion counterexample")
    require(record["matrix"] == [1, 256, 128], "Wrong M/K/N interface")
    require(record["issues"] == dict(baseline=2, adaptive=1 if eligible else 2),
            "Wrong BF16/FP8 issue count")
    require(record["lhs_bytes_per_issue"] == 256, "Wrong native LHS vector payload")
    require(record["metric"] == "ideal native vector issues; not cycles/energy", "Unjustified metric scope")
    return dict(safe=safe, format=record["format"], eligible=eligible,
                reference_word=reference, forced_word=forced, output_scalars_checked=128)
