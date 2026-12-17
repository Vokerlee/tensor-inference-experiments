"""Frozen GEMM and two equivalent convolution representations for rank tests."""

from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import chain, product
import json

import numpy as np

from contrast_operand_lowering import (
    INPUT, KERNEL_X2, flatten, quantize, source_terms,
)
from learned_column_observer_inputs import PROTOCOL as GEMM_PROTOCOL, captured
from learned_spatial_contrast_lowering import matrix, patches_and_weights
from learned_temporal_contrast_lowering import common_shift, compile_bank
from learned_wan_receiver_admission import PROTOCOL as WAN_PROTOCOL, files, wan_sources
from paired_convolution_lowering import OUTPUT, two_axes
from sana_preparation_cut import lineages, load_protocol


@dataclass(frozen=True)
class Geometry:
    domain: str
    identity: tuple
    route: str
    receiver: str
    weights: np.ndarray
    inputs: tuple
    bias: np.ndarray
    K128: int
    K256: int
    scale_groups: tuple[int, ...] = ()
    exact_weights: np.ndarray | None = None
    exact_bias: tuple[int, ...] = ()

    def encode(self, bits):
        edges = [0]
        for size in self.scale_groups or (len(self.inputs[0]),):
            edges.append(edges[-1] + size)
        assert edges[-1] == len(self.inputs[0])
        return tuple(flatten(quantize(row[start:min(start + 256, end)], bits)
                             for first, end in zip(edges, edges[1:])
                             for start in range(first, end, 256))
                     for row in self.inputs)

    def finite(self, bits):
        original = np.asarray(self.inputs, dtype=np.float64)
        reconstructed = np.asarray(self.encode(bits), dtype=np.float64)
        error = reconstructed - original
        reference = original @ self.weights.T + self.bias
        observed = reconstructed @ self.weights.T + self.bias
        assert np.allclose(observed - reference, error @ self.weights.T,
                           atol=max(np.max(np.abs(reference)), 1.0) * 1e-12, rtol=0.0)
        if self.receiver == "relu":
            reference = np.maximum(0.0, reference)
            observed = np.maximum(0.0, observed)
        return error, reference, observed


def gemm():
    specification = json.loads(GEMM_PROTOCOL.read_bytes())
    weights, rows, bias, _, keys = captured(specification)
    fixed = [flatten(quantize(row[start:start + 256], 8) for start in range(0, len(row), 256)) for row in weights]
    bank = np.asarray(fixed, dtype=np.float64)
    inputs = tuple(tuple(row) for row in rows)
    offset = np.asarray(bias, dtype=np.float64)
    for receiver in ("local", "relu"):
        yield Geometry("gemm-fixed", (keys["layer"], *keys["selected"]), "direct", receiver,
                       bank, inputs, offset, 6, 3, exact_weights=np.asarray(fixed, dtype=object),
                       exact_bias=tuple(bias))


def wan(outputs=None):
    specification = WAN_PROTOCOL.read_bytes()
    spec = json.loads(specification)
    output_count = spec["outputs"] if outputs is None else outputs
    assert output_count in (128, 256)
    frozen = files(spec)
    captured_report = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(captured_report)
    coefficients = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert coefficients["capture_sha256"] == sha256(captured_report).hexdigest()
    banks, cases = {}, {}
    for index, (layer, call) in enumerate(spec["pairs"]):
        native = capture["calls"][call]
        static = coefficients["layers"][layer]
        assert native["layer"] == static["layer"] and native["input_shape"][1] == 256
        assert native["kernel"] == [3, 3, 3] and native["groups"] == 1
        coefficients_file = spec["weights"] + "/" + static["file"]
        assert sha256(frozen[coefficients_file]).hexdigest() == static["sha256"]
        if layer not in banks:
            _, kernels, _ = compile_bank(frozen[coefficients_file], output_count)
            banks[layer] = {}
            for mode in ("filter-difference", "winograd"):
                aligned = [flatten(tuple(coefficient * w for w in band)
                                   for band, coefficient in row) for row in kernels[mode]]
                assert max(abs(value) for row in aligned for value in row) <= 1 << 53
                banks[layer][mode] = np.asarray(aligned, dtype=np.float64)
        source_file = spec["capture"] + "/" + native["arrays"]
        assert sha256(frozen[source_file]).hexdigest() == native["arrays_sha256"]
        position = spec["positions"][index % len(spec["positions"])]
        pair, location, frames = next(wan_sources(frozen[source_file], (position,)))
        shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
        raw = tuple(flatten(tuple(value >> shift for value in tap) for tap in frame) for frame in frames)
        entries = cases.setdefault(layer, [])
        entries.append(((call, pair, location), raw))
    for layer, cases_here in cases.items():
        modes = ("filter-difference", "winograd")
        nominal = {}
        for mode, name, counts in zip(modes, ("im2col", "winograd"), ((108, 54), (54, 27)), strict=True):
            inputs = tuple(flatten(source_terms(mode, raw)) for _, raw in cases_here)
            weights = banks[layer][mode]
            nominal[mode] = np.asarray(inputs, dtype=np.float64) @ weights.T
            identity = (layer, *(order for order, _ in cases_here))
            yield Geometry("wan", identity, name, "temporal-contrast", weights, inputs,
                           np.zeros(output_count), *counts)
        assert np.allclose(nominal[modes[0]], nominal[modes[1]],
                           atol=max(np.max(np.abs(nominal[modes[0]])), 1.0) * 1e-12, rtol=0.0)


def sana():
    protocol = load_protocol()
    sources = lineages(protocol)
    for item in protocol["archives"]:
        for out, position, channels, patch, kernel, _, _ in patches_and_weights(item, protocol["patches"]):
            patches = tuple(matrix(patch[i:i + 16], 4) for i in range(0, len(patch), 16))
            weights = tuple(matrix(kernel[i:i + 9], 3) for i in range(0, len(kernel), 9))
            sites = tuple(product(range(2), repeat=2))
            raw = tuple(tuple(p[y + i][x + j] for p in patches for i, j in product(range(3), repeat=2))
                        for y, x in sites)
            kernel9 = tuple(4 * w[i][j] for w in weights for i, j in product(range(3), repeat=2))
            direct = np.kron(np.eye(4, dtype=int), np.asarray(kernel9, dtype=object)[None, :])
            input_planes = [two_axes(INPUT, p) for p in patches]
            weight_planes = [two_axes(KERNEL_X2, w) for w in weights]
            planes = tuple(tuple(p[i][j] for p in input_planes) for i, j in product(range(4), repeat=2))
            wino = np.asarray([flatten(tuple(OUTPUT[y][i] * OUTPUT[x][j] * w[i][j] for w in weight_planes)
                                       for i, j in product(range(4), repeat=2)) for y, x in sites], dtype=object)
            a = direct @ np.asarray(flatten(raw), dtype=object)
            b = wino @ np.asarray(flatten(planes), dtype=object)
            assert np.array_equal(a, b)
            identity = (item["operator"], sources[item["operator"]], out, position, channels)
            grouping = {"im2col": raw, "winograd": planes}
            for route, linear in (("im2col", direct), ("winograd", wino)):
                kept_groups = grouping[route]
                for receiver in ("local", "relu", "horizontal"):
                    if receiver == "horizontal":
                        cut = np.asarray(((-1, 1, 0, 0), (0, 0, -1, 1)))
                        output = cut @ linear
                    else:
                        output = linear
                    issues = tuple(sum(-(-len(row) // width) for row in kept_groups) for width in (128, 256))
                    # Keep archive scale groups separate without adding
                    # their known physical padding to the uncertainty space.
                    yield Geometry("sana", identity, route, receiver, output.astype(np.float64),
                                   (flatten(kept_groups),), np.zeros(output.shape[0]), *issues,
                                   tuple(map(len, kept_groups)), exact_weights=output)
