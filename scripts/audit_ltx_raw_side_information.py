"""Verify exact raw recovery using already prepared narrow operands as predictors."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from math import frexp, fsum, ldexp
from pathlib import Path
import struct
from zipfile import ZipFile

from audit_ltx_source_state import frozen_calendar, frozen_geometries
from binary_receiver_cut import residual_cut
from ltx_banked_lowering_schedule import MODES, PATCH, ROOT
from ltx_common_mode_gate import NATIVE, NATIVE_CAPTURE, checked_file, read_files
from ltx_lowering_receiver_comparison import load_array
from paired_convolution_lowering import INPUT


LANES = 16
PACKET = 256
OPERATOR_IDS = {1, 23, 33, 44}
TILES = tuple(product(range(2), (0, 2), (0, 2)))
PIXELS = tuple(product(*(range(n) for n in PATCH)))
INVERSE_X2 = ((2, 1, 1, 0), (0, 1, -1, 0), (0, 1, 1, 0), (0, 1, -1, -2))


def word(value):
    fp32, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (fp32 + 0x7fff + ((fp32 >> 16) & 1)) >> 16
    assert rounded & 0x7f80 != 0x7f80
    return rounded


def value(raw):
    return struct.unpack("<f", struct.pack("<I", raw << 16))[0]


def raw_index(channels, t, y, x, channel):
    return (((t * 6 + y) * 6 + x) * channels) + channel


def narrow(values):
    """Fixed-scale, symmetric POT control with an identical 256+4 B packet shape."""
    peak = max(map(abs, values))
    power = frexp(peak)[1] - 8 if peak else 0
    while round(ldexp(peak, -power)) > 127:
        power += 1
    codes = tuple(round(ldexp(x, -power)) for x in values)
    return codes, power


def direct_packets(raw, channels):
    packets = []
    sources = {}
    for (t, y, x), (dy, dx) in product(TILES, product(range(2), repeat=2)):
        indices = [raw_index(channels, t + kt, y + dy + ky, x + dx + kx, lane)
                   for kt, ky, kx, lane in product(range(3), range(3), range(3), range(channels))]
        for start in range(0, len(indices), PACKET):
            part = indices[start:start + PACKET]
            for lane, pos in enumerate(part):
                sources.setdefault(pos, ((len(packets), lane, 4),))
            packets.append(narrow([raw[i] for i in part]))
    return packets, tuple(sources[i] for i in range(len(raw)))


def winograd_packets(raw, channels):
    packets = []
    bases = {}
    for t0, y0, x0 in TILES:
        for py, px in product(range(4), repeat=2):
            support = tuple((y0 + dy, x0 + dx, sy * sx) for (dy, sy), (dx, sx)
                            in product(enumerate(INPUT[py]), enumerate(INPUT[px])) if sy and sx)
            plane = [value(word(fsum(sign * raw[raw_index(channels, t0 + dt, y, x, lane)]
                                          for y, x, sign in support)))
                     for dt, lane in product(range(3), range(channels))]
            bases[t0, y0, x0, py, px] = len(packets)
            packets.extend(narrow(plane[begin:begin + PACKET]) for begin in range(0, len(plane), PACKET))

    def predictors(t, y, x, lane):
        t0, y0, x0 = int(t == 3), 2 * int(y > 2), 2 * int(x > 2)
        fragment, offset = divmod((t - t0) * channels + lane, PACKET)
        return tuple((bases[t0, y0, x0, py, px] + fragment, offset, sy * sx)
                     for (py, sy), (px, sx) in product(enumerate(INVERSE_X2[y - y0]),
                                                        enumerate(INVERSE_X2[x - x0])) if sy and sx)

    return packets, tuple(predictors(*pixel, lane) for pixel, lane in product(PIXELS, range(channels)))


def predict(packets, evidence):
    return word(fsum(ldexp(packets[index][0][lane] * scale4, packets[index][1] - 2)
                     for index, lane, scale4 in evidence))


def order_key(raw):
    return raw ^ (0xffff if raw & 0x8000 else 0x8000)


def unordered_key(key):
    return key ^ (0x8000 if key & 0x8000 else 0xffff)


def pack(values, width):
    values = tuple(values)
    result = sum(value << (width * index) for index, value in enumerate(values))
    return result.to_bytes(-(-len(values) * width // 8), "little")


def unpack(payload, count, width):
    bits = int.from_bytes(payload, "little")
    return tuple((bits >> (index * width)) & ((1 << width) - 1) for index in range(count))


def standalone(raw):
    maximum = max((x >> 7) & 255 for x in raw)
    deltas = [maximum - ((x >> 7) & 255) for x in raw]
    codes = [(min(delta, 15) << 8) | (x & 127) | ((x >> 8) & 128) for x, delta in zip(raw, deltas, strict=True)]
    escapes = bytes((x >> 7) & 255 for x, d in zip(raw, deltas, strict=True) if d >= 15)
    return min((b"\0" + struct.pack(f"<{LANES}H", *raw),
                bytes((1, maximum)) + pack(codes, 12) + escapes), key=len)


def conditional(raw, predictors):
    delta = [order_key(x) - order_key(p) for x, p in zip(raw, predictors, strict=True)]
    codes = [2 * abs(x) - (x < 0) for x in delta]
    trials = []
    for width in (2, 4, 6, 8, 10, 12, 14):
        escape = (1 << width) - 1
        tails = [x for x, code in zip(raw, codes, strict=True) if code >= escape]
        trials.append(bytes((width,)) + pack((min(code, escape) for code in codes), width)
                      + struct.pack(f"<{len(tails)}H", *tails))
    return min(trials, key=len)


def decode(frame, predictor=None):
    mode = frame[0]
    if mode == 0:
        return struct.unpack(f"<{LANES}H", frame[1:])
    if mode == 1:
        size = LANES * 12 // 8
        tails = iter(frame[2 + size:])
        output = []
        for code in unpack(frame[2:2 + size], LANES, 12):
            exponent = frame[1] - (code >> 8) if code >> 8 != 15 else next(tails)
            output.append((exponent << 7) | (code & 127) | ((code & 128) << 8))
    else:
        assert predictor is not None
        size = LANES * mode // 8
        tails = (raw for raw, in struct.iter_unpack("<H", frame[1 + size:]))
        output = []
        for pred, code in zip(predictor, unpack(frame[1:1 + size], LANES, mode), strict=True):
            if code == (1 << mode) - 1:
                output.append(next(tails))
            else:
                difference = -(code + 1) // 2 if code & 1 else code // 2
                output.append(unordered_key(order_key(pred) + difference))
    assert next(tails, None) is None
    return tuple(output)


def needed_lanes(frame):
    """A literal escape uses its stored BF16 word and bypasses the predictor."""
    width = frame[0]
    size = LANES * width // 8
    marker = (1 << width) - 1
    return tuple(index for index, code in enumerate(unpack(frame[1:1 + size], LANES, width)) if code != marker)


def beats(spans, quantum):
    return {beat for lo, hi in spans for beat in range(lo // quantum, -(-hi // quantum))}


def query(frames, children, positions, *, quantum):
    """Count packed address demand with separate aligned data, directory and packet planes."""
    sizes = [sum(len(block) for block in point) for point in frames]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    packet_lanes = {(index, lane) for point in positions for index, lane in children[point]}
    code = beats(((index * PACKET + lane, index * PACKET + lane + 1) for index, lane in packet_lanes), quantum)
    metadata = beats(((index * 4, index * 4 + 4) for index, _ in packet_lanes), quantum)
    arena = beats(((offsets[point], offsets[point + 1]) for point in positions), quantum)
    directory = beats(((4 * point, 4 * (point + 2)) for point in positions), quantum)
    required_packets = {index for index, _ in packet_lanes}
    directory_entries = {index for point in positions for index in (point, point + 1)}
    return dict(payload_read_bytes=sum(sizes[point] for point in positions) + 4 * len(directory_entries),
                backing_transaction_bytes=(len(arena) + len(directory)) * quantum,
                base_transaction_bytes=(len(code) + len(metadata)) * quantum,
                retained_full_packet_bytes=260 * len(required_packets),
                retained_selected_codes_and_scales=len(packet_lanes) + 4 * len(required_packets),
                touched_packets=len(required_packets))


def adopt(groups, resident):
    """Find the best independent/conditional mix with paid shared whole packets."""
    combined = Counter()
    for gain, packets in groups:
        combined[frozenset(packets - resident)] += gain
    free = combined.pop(frozenset(), 0)
    while combined:
        potential = Counter()
        for packets, gain in combined.items():
            for packet in packets:
                potential[packet] += gain
        dominated = {packet for packet, gain in potential.items() if gain <= 260}
        if not dominated:
            break
        combined = Counter({packets: gain for packets, gain in combined.items() if packets.isdisjoint(dominated)})
    if not combined:
        return dict(net_saving=free, suffix_saving=free, extra_packet_bytes=0)

    bundles = list(combined.items())
    packets = sorted(set().union(*combined))
    vertices = {packet: len(bundles) + index for index, packet in enumerate(packets)}
    source = len(bundles) + len(packets)
    sink = source + 1
    network = [defaultdict(int) for _ in range(sink + 1)]
    prohibit = sum(combined.values()) + 1

    def arc(left, right, cap):
        network[left][right] = cap
        network[right][left] = 0

    for i, (needed, gain) in enumerate(bundles):
        arc(source, i, gain)
        for packet in needed:
            arc(i, vertices[packet], prohibit)
    for vertex in vertices.values():
        arc(vertex, sink, 260)
    selected = residual_cut(network, source, sink)
    bytes_saved = free + sum(gain for i, (_, gain) in enumerate(bundles) if i in selected)
    bought = 260 * sum(vertex in selected for vertex in vertices.values())
    return dict(net_saving=bytes_saved - bought, suffix_saving=bytes_saved, extra_packet_bytes=bought)


def evaluate(raw, channels, mode, calendars):
    raw_words = tuple(map(word, raw))
    make = direct_packets if mode == MODES[0] else winograd_packets
    packets, references = make(raw, channels)
    estimates = tuple(predict(packets, refs) for refs in references)
    storage = {name: [] for name in ("independent", "borrowed", "live-panel", "live-tile")}
    bases = {name: [] for name in storage if name != "independent"}
    operations = Counter()
    gains = []
    for pixel in range(len(PIXELS)):
        point_frames = {name: [] for name in storage}
        point_dependencies = {name: set() for name in bases}
        for first in range(pixel * channels, (pixel + 1) * channels, LANES):
            block = slice(first, first + LANES)
            original, predicted = raw_words[block], estimates[block]
            incoherent, informed = standalone(original), conditional(original, predicted)
            assert decode(incoherent) == decode(informed, predicted) == original
            point_frames["independent"].append(incoherent)
            used = needed_lanes(informed)
            retained_inputs = tuple(references[first + lane] for lane in used)
            partial_predictor = tuple(predicted[lane] if lane in used else None for lane in range(LANES))
            assert decode(informed, partial_predictor) == original
            values_needed = {(index, lane) for refs in retained_inputs for index, lane, _ in refs}
            uses = {index for index, _ in values_needed}
            if len(informed) < len(incoherent):
                gains.append((len(incoherent) - len(informed), uses))
            for name in bases:
                available = name == "borrowed" or uses <= calendars[name]
                chosen = informed if available and len(informed) < len(incoherent) else incoherent
                point_frames[name].append(chosen)
                if chosen is informed:
                    point_dependencies[name].update(values_needed)
                    operations[f"{name}/groups"] += 1
                    operations[f"{name}/prediction_terms"] += sum(map(len, retained_inputs))
                    operations[f"{name}/literal_escapes"] += LANES - len(used)
        for name, frames in point_frames.items():
            storage[name].append(frames)
        for name, dependencies in point_dependencies.items():
            bases[name].append(dependencies)

    summaries = {}
    for name, frames in storage.items():
        dependencies = bases.get(name, [()] * len(frames))
        sizes = sum(len(block) for point in frames for block in point) + 4 * (len(frames) + 1)
        profiles = {}
        for half, quantum in product((0, 1), (64, 256)):
            positions = [pos for pos, (_, _, x) in enumerate(PIXELS) if (x >= 3) == bool(half)]
            touched = query(frames, dependencies, positions, quantum=quantum)
            assert len(positions) == len(PIXELS) // 2
            profiles[f"{half}/{quantum}"] = touched
        required_codes = set().union(*dependencies)
        required_packets = {index for index, _ in required_codes}
        summaries[name] = dict(retained_bytes=sizes, retained_full_packet_bytes=len(required_packets) * 260,
                               retained_selected_codes_and_scales=len(required_codes) + 4 * len(required_packets),
                               sparse=sizes + len(required_codes) + 4 * len(required_packets), queries=profiles)
    selection = {key: adopt(gains, resident) for key, resident in
                 (("cold", set()), ("panel", calendars["live-panel"]), ("tile", calendars["live-tile"]))}
    for key in ("panel", "tile"):
        assert selection[key]["net_saving"] >= summaries["independent"]["retained_bytes"] - summaries[f"live-{key}"]["retained_bytes"]
    return dict(raw_bytes=2 * len(raw), full_base_packets=len(packets), stores=summaries,
                operations=operations, optimal_whole_packet_retention=selection)


def controls():
    cases = 0
    values = (0, 0x8000, 0x0001, 0x8001, 0x3f80, 0xbf80, 0x3fff, 0xc800, 0x7f7f, 0xff7f)
    for a, b in product(values, repeat=2):
        raw = (a, b) * (LANES // 2)
        pred = (b, a) * (LANES // 2)
        frame = conditional(raw, pred)
        used = needed_lanes(frame)
        assert decode(standalone(raw)) == decode(frame, tuple(p if i in used else None for i, p in enumerate(pred))) == raw
        cases += 1
    for i, j in product(range(4), repeat=2):
        value2 = sum(INVERSE_X2[i][k] * INPUT[k][j] for k in range(4))
        assert value2 == 2 * (i == j)
        cases += 1
    for gains, resident in product(product((121, 145, 262), repeat=3), (set(), {0}, {1})):
        groups = list(zip(gains, ({0}, {0, 1}, {1}), strict=True))
        recovered = max(sum(groups[i][0] for i in range(3) if use[i])
                        - 260 * len(set().union(*(groups[i][1] for i in range(3) if use[i])) - resident)
                        for use in product((False, True), repeat=3))
        assert adopt(groups, resident)["net_saving"] == recovered
        cases += 1
    return cases


def experiment():
    native = read_files(NATIVE)
    records = {}
    for parent_run, shape, ids, schedules in frozen_geometries():
        operators = OPERATOR_IDS.intersection(ids)
        if not operators:
            continue
        channels, _ = shape
        for operator in sorted(operators):
            relative = f"{NATIVE_CAPTURE}/call{operator:03d}.npz"
            with ZipFile(checked_file(NATIVE, relative, native)) as archive:
                dims, data = load_array(archive, "patches", "<f4")
            assert dims[1:] == (channels, *PATCH)
            calendars = {}
            for mode in MODES:
                entries = {}
                for order, label in (("panel-major", "live-panel"), ("tile-major", "live-tile")):
                    inputs, begin, meta = frozen_calendar(*shape, mode, order, schedules[mode, order])
                    words, reads, _, last_accept, latency = inputs
                    until = max(reads.values()) + 256
                    entries[label] = {i for i in range(len(words)) if begin + i + latency <= until < last_accept[i]}
                    entries["count"] = meta["packets"]
                calendars[mode] = entries
            for region in range(min(2, dims[0])):
                raw = tuple(data[(((region * channels + c) * 4 + t) * 6 + y) * 6 + x]
                            for (t, y, x), c in product(PIXELS, range(channels)))
                assert all(value(word(x)) == x for x in raw)
                row = {mode: evaluate(raw, channels, mode, calendars[mode]) for mode in MODES}
                assert all(result["full_base_packets"] == calendars[mode]["count"] for mode, result in row.items())
                assert row[MODES[0]]["stores"]["independent"] == row[MODES[1]]["stores"]["independent"]
                records[f"{operator}/{region}"] = row
    assert {int(label.split("/")[0]) for label in records} == OPERATOR_IDS
    return dict(parent_run=parent_run, controls=controls(), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']} codec controls and both predictors on {len(result['records'])} LTX patches.")


if __name__ == "__main__":
    main()
