"""Price rounded packet prefixes under matched receiver error certificates."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped, minimum_header
from conv_lattice_promotion import raw_integer, source_arrays
from lowbit_convolution_vector_contract import AT, BT


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-budgeted-issues-20261216/protocol.json"
G2 = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
UNIT = -148
LANES = 256
POLICIES = ("l1", "centered", "received", "realized")


def matrix_transform(basis, values):
    inner = [[sum(a * b for a, b in zip(row, col, strict=True))
              for col in zip(*values, strict=True)] for row in basis]
    return [[sum(a * b for a, b in zip(row, col, strict=True)) for col in basis] for row in inner]


def weights(channels, outputs, family):
    result = []
    for output, channel in product(range(outputs), range(channels)):
        values = [1 + (13 * channel + 7 * output + 5 * i + 3 * j + channel * (i+1)) % 5
                  for i, j in product(range(3), repeat=2)]
        if family == "signed":
            values = [value * (-1 if (channel + output + 3*index) % 4 < 2 else 1)
                      for index, value in enumerate(values)]
        result.append(tuple(values))
    return result


def term_axes(ty, tx):
    return [AT[y][ty] * AT[x][tx] for y,x in product(range(2), repeat=2)]


def blocks(pairs, filters, outputs, path):
    tiles = [[raw_integer(word) << 15 for word in tile] for tile in source_arrays(pairs)]
    channels = len(tiles)
    if path == "im2col":
        packed_weights = [[4 * filters[o*channels+c][tap]
                           for tap, c in product(range(9), range(channels))] for o in range(outputs)]
        for site, (y, x) in enumerate(product(range(2), repeat=2)):
            row = [tiles[c][4*(y+i)+x+j] for i,j,c in product(range(3), range(3), range(channels))]
            mask = [int(site == dest) for dest in range(4)]
            for start in range(0, len(row), LANES):
                yield row[start:start+LANES], [w[start:start+LANES] for w in packed_weights], mask
    else:
        activations = [matrix_transform(BT, [tile[i:i+4] for i in range(0,16,4)]) for tile in tiles]
        transformed = [matrix_transform(G2, [f[i:i+3] for i in range(0,9,3)]) for f in filters]
        for ty, tx in product(range(4), repeat=2):
            row = [tile[ty][tx] for tile in activations]
            kernel = [[transformed[o*channels+c][ty][tx] for c in range(channels)]
                      for o in range(outputs)]
            yield row, kernel, term_axes(ty, tx)


def round_group(operands, bits):
    cap = (1 << (bits - 1)) - 1
    maximum = max(map(abs, operands))
    header = minimum_header(maximum, UNIT, cap) if maximum else 0
    step = 1 << (header - UNIT)
    codes = []
    for value in operands:
        quotient, rest = divmod(abs(value), step)
        up = 2 * rest > step or (2 * rest == step and quotient % 2 == 1)
        code = quotient + up
        assert code <= cap
        codes.append(code if value >= 0 else -code)
    return header, [code * step - value for code, value in zip(codes, operands, strict=True)]


def enclosure(total, absolute, minimum, maximum, gain):
    center = (minimum + maximum) * total * gain
    radius = (maximum - minimum) * absolute * abs(gain)
    l1 = 2 * max(abs(minimum), abs(maximum)) * absolute * abs(gain)
    # Bounds are in twice-output units, so no fractional midpoint is needed.
    return -l1, l1, max(-l1, center - radius), min(l1, center + radius)


def block_observation(row, kernel, mask, bits):
    assert len(row) == LANES
    header, error = round_group(row, bits)
    result = dict(header=header, reference=[], error=[], source_hi=[], l1=[], lower=[], upper=[])
    moments = (sum(row), sum(map(abs, row)), sum(error), sum(map(abs, error)))
    for weights_row in kernel:
        low, high = min(weights_row), max(weights_row)
        ref = sum(value * weight for value, weight in zip(row, weights_row, strict=True))
        err = sum(value * weight for value, weight in zip(error, weights_row, strict=True))
        for gain in mask:
            src = enclosure(*moments[:2], low, high, gain)
            e0, e1, e2, e3 = enclosure(*moments[2:], low, high, gain)
            assert e0 <= e2 <= 2*err*gain <= e3 <= e1
            result["reference"].append(2 * ref * gain)
            result["error"].append(2 * err * gain)
            result["source_hi"].append(src[-1])
            result["l1"].append(e1)
            result["lower"].append(e2)
            result["upper"].append(e3)
    result["moments"] = moments
    return result


def relu(value):
    return max(0, value)


def compare_prefixes(records, biases):
    count = len(records[0]["reference"])
    reference = [sum(block["reference"][i] for block in records) for i in range(count)]
    upper_source = [sum(block["source_hi"][i] for block in records) for i in range(count)]
    assert all(value <= bound for value, bound in zip(reference, upper_source, strict=True))
    order = sorted(range(len(records)), key=lambda index: (max(records[index]["l1"]), index))
    statistics = []
    actual, radii, lower, upper = [[0] * count for _ in range(4)]
    for prefix in range(len(order)+1):
        if prefix:
            record = records[order[prefix-1]]
            for dest, key in ((actual, "error"), (radii, "l1"), (lower, "lower"), (upper, "upper")):
                for index,value in enumerate(record[key]):
                    dest[index] += value
        projected = [max(-lo, hi) for lo,hi in zip(lower, upper, strict=True)]
        for name, bias in biases(reference).items():
            upper_preact = [hi + b for hi,b in zip(upper_source, bias, strict=True)]
            # For a fixed signed error, absolute ReLU change is monotone
            # in the preactivation. The upper endpoint suffices for both signs.
            received = max(max(relu(x) - relu(x+lo), relu(x+hi) - relu(x))
                           for x,lo,hi in zip(upper_preact, lower, upper, strict=True))
            realized = max(abs(relu(y+b+e) - relu(y+b))
                           for y,b,e in zip(reference, bias, actual, strict=True))
            stats = [max(radii), max(projected), received, realized]
            assert all(a >= b for a,b in zip(stats, stats[1:]))
            statistics.append(dict(prefix=prefix, receiver=name, bounds=stats))
    return reference, upper_source, order, statistics


def biases(reference):
    return {"relu": [0] * len(reference),
            "threshold": [-reference[index//4*4+1] for index in range(len(reference))]}


def select(stats, denominator, amplitude, receiver, count):
    selected = {}
    for index,name in enumerate(POLICIES):
        result = max(item["prefix"] for item in stats if item["receiver"] == receiver
                     and item["bounds"][index] * denominator <= amplitude)
        issues = 2 * count - result
        selected[name] = dict(narrow=result, issues=issues, lhs_bytes=256*issues,
                              scale_bytes=2*result, external_returns=512*issues)
    return selected


def evaluate(key, pairs, family, outputs, bits, path, denominators):
    filters = weights(len(pairs)//8, outputs, family)
    records = [block_observation(*item, bits) for item in blocks(pairs, filters, outputs, path)]
    reference, upper_source, order, stats = compare_prefixes(records, biases)
    amplitude = max(max(map(abs, reference)), 1 << 151)
    selected = {f"{receiver}/{denom}": select(stats, denom, amplitude, receiver, len(records))
                for receiver,denom in product(biases(reference), denominators)}
    return dict(key=key, path=path, family=family, bits=bits, records=records,
                reference=reference, upper_source=upper_source, order=order, stats=stats,
                amplitude=amplitude, selected=selected, local_returns=512*(4 if path=="im2col" else 16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    cases = []
    for spec in protocol["archives"]:
        for key, source in grouped(spec, protocol):
            assert all(word & 65535 == 0 for pair in source for word in pair)
            pairs = [(left>>16, right>>16) for left,right in source]
            for family,bits,path in product(protocol["weight_families"], protocol["widths"],
                                            ("im2col","winograd")):
                cases.append(evaluate(key, pairs, family, protocol["active_outputs"], bits,
                                      path, protocol["budget_denominators"]))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(raw).hexdigest(), cases=cases)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Evaluated {len(cases)} matched packet and receiver cases", flush=True)


if __name__ == "__main__":
    main()
