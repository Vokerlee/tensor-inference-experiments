"""Common linear contrast on frozen Wan activations and their own learned filters."""

import gzip
from hashlib import sha256
from itertools import chain
import json
from math import sqrt

from contrast_operand_lowering import (
    MODES, arithmetic, exact, expected_counts, flatten, pair_terms, quantize,
    round_binary, source_terms, weight_terms,
)
from learned_wan_receiver_admission import PROTOCOL, SOURCE_UNIT, dot, files, wan_sources, wan_weights


OPTIONS = (
    ("bf16-preparation", 128, None, None, True),
    ("int8-exact-filter", 256, 8, None, False),
    ("int4-exact-filter", 256, 4, None, False),
    ("int8-w8", 256, 8, 8, False),
    ("int4-w8", 256, 4, 8, False),
)


def common_shift(values):
    nonzero = 0
    for value in values:
        nonzero |= abs(value)
    return (nonzero & -nonzero).bit_length() - 1 if nonzero else 0


def prepare_source(terms, width, bits, unit, use_bf16):
    result = []
    for src in terms:
        if use_bf16:
            src = tuple(round_binary(value, unit, 8, -133) for value in src)
        if bits is not None:
            src = flatten(quantize(src[start:start + width], bits) for start in range(0, len(src), width))
        result.append(src)
    return tuple(result)


def compile_bank(blob, outputs):
    prepared, unit = wan_weights(blob, outputs)
    weight_shift = common_shift(chain.from_iterable(chain.from_iterable(prepared)))
    rows = [tuple(flatten(tuple(value >> weight_shift for value in prepared[frame * 9 + tap][col])
                           for tap in range(9)) for frame in range(3)) for col in range(outputs)]
    kernels = {mode: tuple(weight_terms(mode, filters) for filters in rows) for mode in MODES}
    return rows, kernels, unit + weight_shift


def metrics(values, ref, finite):
    energy = sum(x * x for x in ref)
    err = sum((x - y)**2 for x, y in zip(values, ref, strict=True))
    err32 = sum((x - y)**2 for x, y in zip(finite, ref, strict=True))
    arithmetic_only = sum((x - y)**2 for x, y in zip(finite, values, strict=True))
    return dict(sse=err, sse_fp32=err32, arithmetic_sse=arithmetic_only,
                rms=None if not energy else sqrt(err / energy),
                rms_fp32=None if not energy else sqrt(err32 / energy))


def evaluate(frames, rows, kernels, dot_unit):
    src_shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
    flattened = tuple(flatten(tuple(value >> src_shift for value in tap) for tap in frame) for frame in frames)
    effective_unit = dot_unit + src_shift
    raw_unit = SOURCE_UNIT + src_shift
    left = flatten(flattened[:3])
    right = flatten(flattened[1:])
    local = [(dot(left, flatten(weight)), dot(right, flatten(weight))) for weight in rows]
    reference = tuple(2 * (b - a) for a, b in local)
    results = {}
    for mode in MODES:
        terms = source_terms(mode, flattened)
        values = tuple(pair_terms(terms, kernel) for kernel in kernels[mode])
        assert tuple(exact(items) for items in values) == reference
        output = {}
        for label, width, source_bits, weight_bits, bf16 in OPTIONS:
            activation = prepare_source(terms, width, source_bits, raw_unit, bf16)
            values = [arithmetic(pair_terms(activation, kernel), width, None, weight_bits, effective_unit)
                      for kernel in kernels[mode]]
            assert all(item["issues"] == expected_counts(len(flattened[0]), width)[mode] for item in values)
            output[label] = metrics([item["exact"] for item in values], reference,
                                    [item["fp32"] for item in values]) | dict(k_width=width, issues=values[0]["issues"])
        results[mode] = output
    return dict(reference_energy=sum(value * value for value in reference),
                source_energy=sum(a * a + b * b for a, b in local),
                output_unit=effective_unit - 1, results=results)


def study():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    cap_data = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(cap_data)
    coefficient = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert coefficient["capture_sha256"] == sha256(cap_data).hexdigest()
    banks = {}
    records = []
    for index, (layer, call) in enumerate(spec["pairs"]):
        native = capture["calls"][call]
        static = coefficient["layers"][layer]
        assert native["layer"] == static["layer"] and native["input_shape"][1] == 256
        assert native["kernel"] == [3, 3, 3] and native["groups"] == 1
        weights_name = spec["weights"] + "/" + static["file"]
        assert sha256(frozen[weights_name]).hexdigest() == static["sha256"]
        if layer not in banks:
            banks = {layer: compile_bank(frozen[weights_name], spec["outputs"])}
        source_name = spec["capture"] + "/" + native["arrays"]
        assert sha256(frozen[source_name]).hexdigest() == native["arrays_sha256"]
        position = spec["positions"][index % len(spec["positions"])]
        pair, location, frames = next(wan_sources(frozen[source_name], (position,)))
        result = evaluate(frames, *banks[layer])
        records.append(dict(call=call, layer=layer, graph_layer=native["layer"], temporal_pair=pair,
                            position=location, outputs=spec["outputs"], **result))
    assert len(records) == 6 and all(item["outputs"] == 128 for item in records)
    return dict(protocol=sha256(protocol).hexdigest(), records=records)
