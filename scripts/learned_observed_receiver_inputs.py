"""Frozen learned arithmetic for post-output receiver certificates."""

from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import chain, product
import json

from contrast_operand_error_bound import bound
from contrast_operand_lowering import (
    INPUT, KERNEL_X2, Term, arithmetic, exact, flatten, pair_terms, quantize, round_binary, source_terms,
)
from learned_column_observer_inputs import PROTOCOL as GEMM_PROTOCOL, captured
from learned_spatial_contrast_lowering import matrix, patches_and_weights
from learned_temporal_contrast_lowering import common_shift, compile_bank
from learned_wan_receiver_admission import PROTOCOL as WAN_PROTOCOL, files, wan_sources
from observed_receiver_box import Box
from paired_convolution_lowering import OUTPUT, two_axes
from sana_preparation_cut import lineages, load_protocol


@dataclass(frozen=True)
class Value:
    observed: int
    error: Box
    fine: Box
    exact: int
    issues: int
    packets: int
    fine_updates: int
    prospective: Box | None
    fine_prospective: Box | None


def execute(terms, unit, bits, bias=0, quantize_weights=True, prospective=True):
    """Run the candidate and separately bound its error using group summaries."""
    width = 128 if bits is None else 256
    weight_bits = 8 if bits is not None and quantize_weights else None
    proof = bound(terms, width, bits, weight_bits, unit, prospective=prospective)
    fine = bound(terms, width, bits, weight_bits, unit, observer_group=32, prospective=prospective)
    result = arithmetic(terms, width, bits, weight_bits, unit)
    baseline = exact(terms) + bias
    biased = result["fp32"] + bias
    value = round_binary(biased, unit, 24, -149) if bias else biased
    epilogue = value - biased
    def translated(record):
        return Box(max(record["lower"], -record["absolute"]) - record["roundoff"] + epilogue,
                   min(record["upper"], record["absolute"]) + record["roundoff"] + epilogue)
    error = translated(proof)
    narrower = translated(fine)
    assert error.lo <= narrower.lo <= value - baseline <= narrower.hi <= error.hi
    coarse_prediction, fine_prediction = None, None
    if prospective:
        assert bias == 0
        coarse_prediction, fine_prediction = Box(*proof["output"]), Box(*fine["output"])
        assert coarse_prediction.contains(value) and fine_prediction.contains(value)
    return Value(value, error, narrower, baseline, result["issues"], result["issues"], fine["updates"],
                 coarse_prediction, fine_prediction)


def sana_terms(patches, weights, winograd):
    sites = tuple(product(range(2), repeat=2))
    if not winograd:
        rhs = tuple(w[i][j] for w in weights for i, j in product(range(3), repeat=2))
        return [(Term(tuple(p[y + i][x + j] for p in patches for i, j in product(range(3), repeat=2)),
                      rhs, 4),) for y, x in sites]
    input_planes = [two_axes(INPUT, p) for p in patches]
    weight_planes = [two_axes(KERNEL_X2, w) for w in weights]
    return [tuple(Term(tuple(p[i][j] for p in input_planes), tuple(w[i][j] for w in weight_planes),
                       OUTPUT[y][i] * OUTPUT[x][j])
                  for i, j in product(range(4), repeat=2) if OUTPUT[y][i] and OUTPUT[x][j])
            for y, x in sites]


def sana():
    protocol = load_protocol()
    sources = lineages(protocol)
    for item in protocol["archives"]:
        for out, position, channels, patch, kernel, xu, wu in patches_and_weights(item, protocol["patches"]):
            patches = tuple(matrix(patch[i:i + 16], 4) for i in range(0, len(patch), 16))
            weights = tuple(matrix(kernel[i:i + 9], 3) for i in range(0, len(kernel), 9))
            direct = sana_terms(patches, weights, False)
            spatial = sana_terms(patches, weights, True)
            assert tuple(map(exact, direct)) == tuple(map(exact, spatial))
            variants = {"wide": (direct, None), "d8": (direct, 8), "d4": (direct, 4),
                        "w8": (spatial, 8), "w4": (spatial, 4)}
            values = {mode: tuple(execute(row, xu + wu, bits) for row in rows)
                      for mode, (rows, bits) in variants.items()}
            groups = {
                "wide": (4 * -(-(9 * channels) // 128), 128),
                "d8": (4 * -(-(9 * channels) // 256), 256), "d4": (4 * -(-(9 * channels) // 256), 256),
                "w8": (16 * -(-channels // 256), 256), "w4": (16 * -(-channels // 256), 256),
            }
            identity = (item["operator"], sources[item["operator"]], out, position)
            yield dict(domain="sana", identity=identity, unit=xu + wu, raw_bytes=16 * channels * 2,
                       source_groups=groups, values=values)


def gemm(fixed=False):
    specification = json.loads(GEMM_PROTOCOL.read_bytes())
    weights, rows, bias, _, keys = captured(specification)
    if fixed:
        weights = [flatten(quantize(row[start:start + 256], 8) for start in range(0, len(row), 256))
                   for row in weights]
    for ordinal in range(0, len(rows), 2):
        terms = [(Term(tuple(source), tuple(weight), 1),) for source in rows[ordinal:ordinal + 2]
                 for weight in weights]
        values = {mode: tuple(execute(row, keys["common_exponent"], bits, bias[i % len(bias)],
                                      quantize_weights=not fixed, prospective=False)
                              for i, row in enumerate(terms))
                  for mode, bits in (("wide", None), ("d8", 8), ("d4", 4))}
        yield dict(domain="gemm-fixed" if fixed else "gemm",
                   identity=(keys["layer"], *keys["selected"][ordinal:ordinal + 2]),
                   unit=keys["common_exponent"], raw_bytes=2 * 768 * 2,
                   source_groups={"wide": (12, 128), "d8": (6, 256), "d4": (6, 256)}, values=values)


def wan():
    specification = WAN_PROTOCOL.read_bytes()
    spec = json.loads(specification)
    frozen = files(spec)
    captured_report = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(captured_report)
    coefficients = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert coefficients["capture_sha256"] == sha256(captured_report).hexdigest()
    banks = {}
    for index, (layer, call) in enumerate(spec["pairs"]):
        native = capture["calls"][call]
        static = coefficients["layers"][layer]
        assert native["layer"] == static["layer"] and native["input_shape"][1] == 256
        assert native["kernel"] == [3, 3, 3] and native["groups"] == 1
        coefficients_file = spec["weights"] + "/" + static["file"]
        assert sha256(frozen[coefficients_file]).hexdigest() == static["sha256"]
        if layer not in banks:
            _, kernels, unit = compile_bank(frozen[coefficients_file], spec["outputs"])
            banks = {layer: (kernels, unit)}
        kernels, unit = banks[layer]
        source_file = spec["capture"] + "/" + native["arrays"]
        assert sha256(frozen[source_file]).hexdigest() == native["arrays_sha256"]
        position = spec["positions"][index % len(spec["positions"])]
        pair, location, frames = next(wan_sources(frozen[source_file], (position,)))
        src_shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
        raw = tuple(flatten(tuple(value >> src_shift for value in tap) for tap in frame) for frame in frames)
        choices = {"wide": ("full", None), "d8": ("full", 8), "d4": ("full", 4),
                   "w8": ("winograd", 8), "w4": ("winograd", 4)}
        terms = {mode: tuple(pair_terms(source_terms(mode, raw), kernel) for kernel in kernels[mode])
                 for mode in ("full", "winograd")}
        observed = {label: tuple(execute(row, unit + src_shift, bits) for row in terms[mode])
                    for label, (mode, bits) in choices.items()}
        assert len({tuple(v.exact for v in rows) for rows in observed.values()}) == 1
        groups = {label: (rows[0].issues, 128 if label == "wide" else 256) for label, rows in observed.items()}
        yield dict(domain="wan", identity=(layer, call, pair, location), unit=unit + src_shift,
                   raw_bytes=4 * 2304 * 2, source_groups=groups, values=observed)
