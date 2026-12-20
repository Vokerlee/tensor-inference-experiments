"""Check 128-byte feedback records with low-bit lanes and exact escapes."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct

import numpy as np

from feedback_lane_metadata_frontier import CUTS, GRN, WAN, error
from grn_fc2_feedback_precision import (
    BLOCKS, K, N, POSITIONS, convert, dot_segment, load, operands, restore_units, round_bf16,
)
from retained_bf16_packet import pack, unpack
from wan_endpoint_action_sets import CONTRAST, LIMITS
from wan_endpoint_projection_reuse import DIRECT, PROTOCOL, direct_output, get_weights, normed, window_inputs
from wan_feedback_precision_stress import PATTERNS, TILE_K


CAP = 128
GUARD_BYTES = 4
RANKS = ("error", "recenter", "fixed")


def scale(row, bits):
    high = max(float(np.max(abs(row))), 2.0**-120)
    return int(np.ceil(np.log2(high / ((1 << (bits - 1)) - 1))))


def integers(row, bits, exponent):
    maximum = (1 << (bits - 1)) - 1
    return np.rint(np.ldexp(row.astype(np.float64), -exponent)).clip(-maximum, maximum).astype(np.int16)


def from_codes(values, exponent):
    return np.ldexp(np.asarray(values, dtype=np.float64), exponent).astype(np.float32)


def width(lanes, bits, rescued, mode):
    coded = ((lanes - rescued) * bits + 7) // 8
    control = 1 + (lanes + 7) // 8 + GUARD_BYTES if mode != "fixed" else 0
    return control + 2 + coded + 4 * rescued


def budget(lanes, bits, mode):
    return max((n for n in range(lanes) if width(lanes, bits, n, mode) <= CAP), default=None)


def stable_top(values, count):
    assert count <= len(values)
    return np.argsort(-values, kind="stable")[:count]


def record(row, bits, mode, fixed=None):
    lanes = len(row)
    count = budget(lanes, bits, mode)
    assert count is not None
    if mode == "fixed":
        assert fixed is not None and len(fixed) == count
        escapes = fixed
    elif mode == "recenter":
        escapes = stable_top(abs(row.astype(np.float64)), count)
    else:
        covering = scale(row, bits)
        approx = from_codes(integers(row, bits, covering), covering)
        escapes = stable_top(abs(row.astype(np.float64) - approx), count)
    mask = np.zeros(lanes, dtype=bool)
    mask[escapes] = True
    inliers = row[~mask]
    exponent = scale(inliers if mode == "recenter" else row, bits)
    limit = (1 << (bits - 1)) - 1
    codes = integers(inliers, bits, exponent)
    header = struct.pack("<h", exponent)
    if mode != "fixed":
        flags = np.packbits(mask, bitorder="little").tobytes()
        header += bytes([bits]) + flags + bytes(GUARD_BYTES)
    payload = header + pack((codes + limit).tolist(), bits) + row[mask].astype("<f4").tobytes()
    assert len(payload) == width(lanes, bits, count, mode) <= CAP
    stored_exp, = struct.unpack_from("<h", payload)
    if mode != "fixed":
        head = 3 + (lanes + 7) // 8
        used = np.unpackbits(np.frombuffer(payload[3:head], dtype=np.uint8), bitorder="little")[:lanes].astype(bool)
        assert payload[2] == bits and np.array_equal(used, mask)
    else:
        used = mask
    start = len(header)
    end = start + ((lanes - count) * bits + 7) // 8
    restored = np.empty(lanes, dtype=np.float32)
    restored[used] = np.frombuffer(payload[end:], dtype="<f4")
    restored[~used] = from_codes(np.asarray(unpack(payload[start:end], lanes - count, bits)) - limit, stored_exp)
    assert np.array_equal(restored[used].view(np.uint32), row[used].view(np.uint32))
    assert np.array_equal(restored[~used], from_codes(codes, exponent))
    return restored


def masks(prefixes, bits):
    count = budget(prefixes[0].shape[-1], bits, "fixed")
    result = []
    for rows in prefixes:
        errs = []
        for row in rows:
            exponent = scale(row, bits)
            nominal = from_codes(integers(row, bits, exponent), exponent)
            errs.append((row.astype(np.float64) - nominal) ** 2)
        result.append(stable_top(np.sum(errs, axis=0), count))
    return result


def trajectories(forward, initial, cuts, total, sequences, fixed):
    labels = list(sequences)
    rows = len(initial)
    state = np.tile(initial, (len(labels), 1))
    start = 0
    for save, stop in enumerate((*cuts, total)):
        state = forward(start, stop, state)
        start = stop
        if stop == total:
            return dict(zip(labels, state.reshape(len(labels), *initial.shape), strict=True))
        for index, name in enumerate(labels):
            step = sequences[name][save]
            part = state[index * rows:(index + 1) * rows]
            for i, current in enumerate(part):
                if isinstance(step, str) and step != "int4":
                    restored = convert(current, step)
                    assert restored is not None
                    part[i] = restored
                elif step == "int4":
                    exponent = scale(current, 4)
                    part[i] = from_codes(integers(current, 4, exponent), exponent)
                else:
                    bits, kind = step
                    part[i] = record(current, bits, kind, fixed[bits][save] if kind == "fixed" else None)


def base_menu(lanes):
    uniform = ["int4"] + (["int8"] if lanes + 2 <= CAP else [])
    menu = {f"{first}/{second}": (first, second) for first, second in product(uniform, repeat=2)}
    menu.update({name: (name, name) for name in ("fp32", "bf16", "fp16", "int8")})
    return menu


def mixed_menu(lanes):
    return {f"{bits}-{kind}": ((bits, kind), (bits, kind)) for bits in (4, 8) for kind in RANKS
            if (count := budget(lanes, bits, kind)) is not None and count > 0}


def grn():
    prior_bytes = GRN.read_bytes()
    archived = json.loads(gzip.decompress(prior_bytes))
    results = []
    for index in BLOCKS:
        operands_archive = load(index, POSITIONS)
        weights, x, intercept = operands(operands_archive)
        weight = restore_units(weights, -149).astype(np.float64)
        lhs = restore_units(x, -149)
        bias = np.ldexp(np.asarray(intercept, dtype=np.float64), -298)
        initial = np.zeros((len(lhs), N), dtype=np.float32)
        exact = dot_segment(lhs, weight, 0, K, initial)
        reference = round_bf16((exact.astype(np.float64) + bias).astype(np.float32))
        prefix = [dot_segment(lhs, weight, 0, cut, initial) for cut in CUTS]
        split = len(lhs) // 2

        def forward(start, stop, state):
            return dot_segment(np.tile(lhs, (len(state) // len(lhs), 1)), weight, start, stop, state)

        menu = {**base_menu(N), **mixed_menu(N)}
        used = {mode: masks([x[:split] for x in prefix], mode)
                for mode in (4, 8) if budget(N, mode, "fixed") is not None}
        values = trajectories(forward, initial, CUTS, K, menu, used)
        metrics = {name: error(round_bf16((state.astype(np.float64) + bias).astype(np.float32)), reference)
                   for name, state in values.items()}
        baseline = next(row for row in archived["results"] if row["block"] == index)
        assert baseline["hashes"] == operands_archive[-1]
        classifications = {}
        for divisor in (128, 256):
            old = [row for row in baseline["rows"] if row["cuts"] == list(CUTS) and row["divisor"] == divisor]
            assert [r["position"] for r in old] == list(POSITIONS)
            for mode in ("fp32", "bf16", "fp16", "int8"):
                assert np.array_equal(metrics[mode] <= 1 / divisor,
                                      [r["modes"][mode]["bf16_error"] <= 1 / divisor for r in old])
            allowed = [m for m in menu if "/" in m or "-" in m]
            counts = {name: [int(np.count_nonzero(v[:split] <= 1 / divisor)),
                             int(np.count_nonzero(v[split:] <= 1 / divisor))]
                      for name, v in metrics.items()}
            union = np.any([metrics[name][split:] <= 1 / divisor for name in allowed], axis=0)
            classifications[divisor] = dict(passes=counts, best_hindsight_half_slot=int(union.sum()))
        results.append(dict(block=index, lengths=[split, len(lhs) - split], classifications=classifications,
                            fixed_masks={str(k): [a.tolist() for a in v] for k, v in used.items()}))
        print("ConvNeXt", index, flush=True)
    return dict(control_sha256=sha256(prior_bytes).hexdigest(), results=results)


def wan_advance(terms, start, stop, state):
    grids = state.reshape(-1, 4, 128)
    for term in terms[start:stop]:
        grids = (grids.astype(np.float64) + term).astype(np.float32)
    return grids.reshape(-1, 128)


def wan():
    old_bytes = WAN.read_bytes()
    archive = json.loads(old_bytes)
    locations = {}
    for call, position, raw, blob in window_inputs():
        inputs = raw[DIRECT].reshape(4, -1)
        weight = get_weights(blob, 128)
        filters = weight.transpose(2, 0, 1, 3).reshape(128, -1)
        locations.setdefault(call, []).append((position, sha256(blob).hexdigest(),
                                               normed(direct_output(raw[DIRECT], weight)), inputs, filters))
    outcomes = []
    initial = np.zeros((4, 128), dtype=np.float32)
    for pattern in ("twice_8_16", "twice_24_32"):
        cuts = tuple(k * TILE_K for k in PATTERNS[pattern])
        total = TILE_K * 54
        for call, cohort in locations.items():
            first = (len(cohort) + 1) // 2
            calibration = [[] for _ in cuts]
            for _, _, _, source, weights in cohort[:first]:
                terms = source.T[:cuts[-1], :, None] * weights.T[:cuts[-1], None, :]
                for i, cut in enumerate(cuts):
                    calibration[i].append(wan_advance(terms, 0, cut, initial))
            used = {4: masks([np.concatenate(rows) for rows in calibration], 4)}
            for index, (position, digest, measured, source, weights) in enumerate(cohort):
                terms = source.T[:, :, None] * weights.T[:, None, :]
                wide = normed(wan_advance(terms, 0, total, initial).astype(np.float64))
                assert relative_guard(wide, measured) < 1 / 4096

                def advance(start, stop, state):
                    return wan_advance(terms, start, stop, state)

                menu = {**base_menu(128), **mixed_menu(128)}
                states = trajectories(advance, initial, cuts, total, menu, used)
                results = {}
                for name, state in states.items():
                    received = normed(state.astype(np.float64))
                    rms = relative_guard(received, wide)
                    contrast = relative_guard(CONTRAST @ received, CONTRAST @ wide)
                    results[name] = dict(rms=rms, contrast=contrast)
                old = next(c for c in archive["results"] if c["call"] == call and c["position"] == position)
                assert old["weight_sha256"] == digest
                for mode in ("fp32", "fp16", "bf16", "int8"):
                    ref = next(x for x in old["results"] if x["pattern"] == pattern and x["mode"] == mode)
                    assert abs(results[mode]["rms"] - ref["rms_error"]) < 2**-38
                    assert abs(results[mode]["contrast"] - ref["contrast_error"]) < 2**-38
                outcomes.append(dict(call=call, position=position, held=index >= first, pattern=pattern, errors=results))
        print("Wan", pattern, len(outcomes), flush=True)
    return dict(control_sha256=sha256(old_bytes).hexdigest(), protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                limits=LIMITS, results=outcomes)


def relative_guard(x, y):
    denominator = np.linalg.norm(y)
    numerator = np.linalg.norm(x - y)
    assert denominator > 0 or numerator == 0
    return float(numerator / denominator) if denominator else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("grn", "wan"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = grn() if args.case == "grn" else wan()
    present = {str(n): {name: width(n, seq[0][0], budget(n, *seq[0]), seq[0][1])
                       for name, seq in mixed_menu(n).items()} for n in (N, 128)}
    args.output.write_text(json.dumps(dict(status="complete", cap=CAP, guard_bytes=GUARD_BYTES,
                                          mixed_bytes=present, evidence=evidence), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
