"""Small exact-source FP32 execution model, using only stdlib roundtrips.

The E4/E5 encoder is restricted to the two declared positive source values.
It is not a general FP8 library or a model of arbitrary chip arithmetic.
"""

import struct


FORMATS = {"e4m3fn": (4, 7), "e5m2": (3, 15)}


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fp8_source(value, name):
    if name not in FORMATS or value not in (1.0, 129 / 128):
        raise ValueError("Only the frozen two-value native FP8 source domain is supported")
    precision, bias = FORMATS[name]
    fraction_bits = precision - 1
    fraction = round((value - 1) * (1 << fraction_bits))
    return (bias << fraction_bits) + fraction, 1 + fraction / (1 << fraction_bits)


def execute(lhs, split):
    outputs = []
    first_trace = None
    for column in range(128):
        partials, traces = [], []
        for start in range(0, 256, split):
            accumulator = f32(0)
            trace = [word32(accumulator)]
            for value in lhs[start:start + split]:
                product = f32(value * 1.0)
                accumulator = f32(accumulator + product)
                trace.append(word32(accumulator))
            partials.append(accumulator)
            traces.append(trace)
        result = f32(0)
        merges = [word32(result)]
        for partial in partials:
            result = f32(result + partial)
            merges.append(word32(result))
        outputs.append(word32(result))
        if column == 0:
            first_trace = dict(partials=traces, merges=merges)
    return dict(split=split, outputs=outputs, first_column_trace=first_trace)


def primitive(safe, name):
    if len(safe) != 2 or any(type(x) is not int or x not in (0, 1) for x in safe):
        raise ValueError("Two explicit source safe bits required")
    lhs = [value for bit in safe for value in [1 + (1 - bit) / 128] + [1.0] * 127]
    encoded = [fp8_source(value, name) for value in lhs]
    converted = [pair[1] for pair in encoded]
    baseline = execute(lhs, 128)
    eligible = lhs == converted
    adaptive = execute(converted, 256) if eligible else execute(lhs, 128)
    forced = execute(converted, 256)
    return dict(safe=list(safe), format=name,
                lhs_bf16_words=[word32(value) >> 16 for value in lhs],
                rhs_recipe=dict(shape=[256, 128], bf16_word=0x3F80,
                                fp8_word=fp8_source(1.0, name)[0], value="1"),
                fp8_words=[pair[0] for pair in encoded], eligible=eligible,
                baseline=baseline, adaptive=adaptive, forced_fp8=forced,
                issues=dict(baseline=2, adaptive=1 if eligible else 2),
                matrix=[1, 256, 128], lhs_bytes_per_issue=256,
                metric="ideal native vector issues; not cycles/energy")
