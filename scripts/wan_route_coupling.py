"""Measure source certificates across two hardware convolution lowerings."""

import gzip
from hashlib import sha256
from itertools import chain, product
import json

from contrast_operand_lowering import flatten, quantize, source_terms, weight_terms
from learned_temporal_contrast_lowering import common_shift
from learned_wan_receiver_admission import PROTOCOL, files, wan_sources, wan_weights
from route_coupling_certificate import compile_with_gram, dot, row_gram
from route_coupling_payment import ledger


MODES = ("input-difference", "winograd")
COUNTS = (0, 2, 4, 8, 16)


def functional(kernels):
    """Combine static linear output terms in doubled contrast units."""
    shift = common_shift(chain.from_iterable(chain.from_iterable(kernels)))
    paths = [[], []]
    for lane in range(len(kernels[0])):
        taps = [flatten(tuple(value >> shift for value in kernels[dt * 9 + tap][lane]) for tap in range(9))
                for dt in range(3)]
        for rows, name in zip(paths, MODES, strict=True):
            terms = weight_terms(name, taps)
            rows.append(flatten(tuple(c * value for value in w) for w, c in terms))
    lifted = [tuple(w) + tuple(-v for v in b) for b, w in zip(*paths, strict=True)]
    return paths, lifted


def realize(frames, paths, bits):
    shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
    raw = tuple(flatten(tuple(value >> shift for value in tap) for tap in frame) for frame in frames)
    exact, packed = [], []
    for mode in MODES:
        terms = source_terms(mode, raw)
        coded = tuple(quantize(row[start:start + 256], bits) for row in terms for start in range(0, len(row), 256))
        exact.append(flatten(terms))
        packed.append(flatten(coded))
    direct, wino = [tuple(dot(row, source) for row in rows) for rows, source in zip(paths, exact, strict=True)]
    assert direct == wino
    deltas = [tuple(a - b for a, b in zip(q, x, strict=True)) for q, x in zip(packed, exact, strict=True)]
    q0, q1 = [tuple(dot(row, source) for row in rows) for rows, source in zip(paths, packed, strict=True)]
    error = tuple(b - a for a, b in zip(q0, q1, strict=True))
    return deltas[1] + deltas[0], error, shift


def study(interactions):
    spec_bytes = PROTOCOL.read_bytes()
    spec = json.loads(spec_bytes)
    frozen = files(spec)
    source_bytes = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(source_bytes)
    weights = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert weights["capture_sha256"] == sha256(source_bytes).hexdigest()
    layers = []
    for layer in sorted(set(layer for layer, _ in spec["pairs"])):
        static = weights["layers"][layer]
        weight_blob = frozen[spec["weights"] + "/" + static["file"]]
        assert sha256(weight_blob).hexdigest() == static["sha256"]
        kernels, _ = wan_weights(weight_blob, spec["outputs"])
        paths, lifted = functional(kernels)
        gram = row_gram(lifted)
        banks = {policy: compile_with_gram(lifted, gram, COUNTS, policy) for policy in ("norm", "deletion")}
        details = []
        for _, call in (item for item in spec["pairs"] if item[0] == layer):
            native = capture["calls"][call]
            data = frozen[spec["capture"] + "/" + native["arrays"]]
            assert native["layer"] == static["layer"] and sha256(data).hexdigest() == native["arrays_sha256"]
            grouped = {}
            for pair, position, frames in wan_sources(data, tuple(spec["positions"])):
                grouped.setdefault(pair, []).append((position, frames))
            for pair, bits in product(range(2), (4, 8)):
                views = grouped[pair]
                rows = [realize(frame, paths, bits) for _, frame in views]
                sources, deltas, units = map(tuple, zip(*rows, strict=True))
                min_unit = min(units)
                sources = [tuple(x << (unit - min_unit) for x in row) for row, unit in zip(sources, units, strict=True)]
                deltas = [tuple(x << (unit - min_unit) for x in row) for row, unit in zip(deltas, units, strict=True)]
                details.append(dict(call=call, temporal_pair=pair, bits=bits, positions=[pos for pos, _ in views],
                                    results={policy: interactions(((0, 1),), bank, sources, deltas)[0]
                                             for policy, bank in banks.items()}))
        layers.append(dict(layer=layer, dimension=len(lifted[0]), output_lanes=len(lifted),
                           upper={name: bank.upper for name, bank in banks.items()}, records=details))
    assert len(layers) == 3 and sum(len(layer["records"]) for layer in layers) == 24
    return dict(protocol=sha256(spec_bytes).hexdigest(), modes=MODES, layers=layers,
                payments=ledger(2, 1, 2 * 27 * 256, 2 * 128 * 27 * 256, COUNTS))
