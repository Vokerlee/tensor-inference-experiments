"""Independent native-record and scalar-NHWC source-identity falsification.

No candidate, producer, feeder, NumPy or Torch imports. The proposed ABI and
exact rational IEEE operations are checked; a numerical backend is not run.
"""

import argparse
from collections import defaultdict
import copy
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import struct
import sys

SPECS = [(3, 3, 128, 128), (3, 4, 128, 128), (4, 4, 128, 128),
         (4, 5, 256, 128), (5, 5, 512, 128), (4, 4, 384, 128),
         (4, 4, 256, 256), (4, 5, 512, 256), (5, 5, 1024, 256), (4, 4, 768, 256)]
PATTERNS = ["all-merge-a", "window-swap", "occurrence-cycle"]


def power(exponent):
    return F(2**exponent) if exponent >= 0 else F(1, 2**-exponent)


def integer_rne(value):
    low = value.numerator // value.denominator
    tail = value - low
    return low + (tail > F(1, 2) or (tail == F(1, 2) and low % 2 == 1))


def floor_log(value):
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    return exponent - (value < power(exponent))


def rounded(value, precision=24, minimum=-126, maximum=127):
    value = F(value)
    if not value:
        return value
    sign = -1 if value < 0 else 1
    value = abs(value)
    step = power(max(minimum, floor_log(value)) - precision + 1)
    result = integer_rne(value / step) * step
    assert result <= (2**precision - 1) * power(maximum - precision + 1)
    return sign * result


def bf16_word(value):
    value = rounded(value, 8)
    return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16


def native_record(cell, filler, phases):
    source = [x for u in phases for x in ([F(255, 4) if u else F(127, 2)] +
                                         [F(1) if filler == "ones" else F(0)] * (cell - 1))]
    divided = rounded(max(source) / 127, 53, -1022, 1023)
    step = rounded(divided)
    if step < divided:
        step += power(floor_log(step) - 23)
    codes = [integer_rne(rounded(x / step)) for x in source]
    assert all(-127 <= k <= 127 for k in codes)
    original = list(map(bf16_word, source))
    decoded = [bf16_word(rounded(step * k)) for k in codes]
    failed = original != decoded
    mode, stored_step = (1, F(1)) if failed else (0, step)
    payload = struct.pack("<" + ("H" if failed else "b") * len(source), *(original if failed else codes))
    record = struct.pack("<Bf11x", mode, float(stored_step)) + payload
    assert len(record) % 16 == 0 and record[5:16] == bytes(11)
    stored_mode, stored_float = struct.unpack("<Bf", record[:5])
    stored = F(stored_float)
    if stored_mode:
        replay = list(struct.unpack("<" + "H" * len(source), record[16:]))
        assert stored == 1
    else:
        words = struct.unpack("<" + "b" * len(source), record[16:])
        replay = [bf16_word(rounded(stored * k)) for k in words]
    assert replay == original
    identifier = f"{cell}/{filler}/" + "".join(map(str, phases))
    return dict(id=identifier, cell=cell, filler=filler, phases=list(phases),
                source_words=original, scale=str(step), scale_word=struct.unpack("<I", struct.pack("<f", float(step)))[0],
                codes=codes, decoded_words=decoded, failed=failed, record_hex=record.hex(), bytes=len(record))


def scalar_walk(specification):
    height, width, channels, cell = specification
    result = []
    for row in range(height - 2):
        for column in range(width - 2):
            words = [((row + dy) * width + column + dx) * channels + channel
                     for dy in range(3) for dx in range(3) for channel in range(channels)]
            for position, start in enumerate(range(0, len(words), 2 * cell)):
                block = words[start:start + 2 * cell]
                logical = []
                for first in range(0, len(block), cell):
                    ids = {word // cell for word in block[first:first + cell]}
                    assert len(ids) == 1 and len(block[first:first + cell]) == cell
                    logical.append(ids.pop())
                native = list(dict.fromkeys(word // 128 for word in block))
                result.append(dict(window=row * (width - 2) + column, position=position,
                                   cells=logical, native_cells=native))
    return result


def validate_geometry(record, identifier):
    specification = SPECS[identifier]
    assert record["id"] == identifier and record["specification"] == list(specification)
    height, width, channels, cell = specification
    assert record["count"] == height * width * (channels // cell)
    assert record["occurrences"] == scalar_walk(specification)
    adjacent = defaultdict(set)
    for item in record["occurrences"]:
        if len(item["cells"]) == 2:
            a, b = item["cells"]
            adjacent[a].add(b)
            adjacent[b].add(a)
            if cell == channels == 128:
                ax, ay = a % width, a // width
                bx, by = b % width, b // width
                assert (abs(ax + 2 * ay - bx - 2 * by), abs(ay - by)) in ((1, 0), (0, 1))
    disjoint = all(len(peers) <= 1 for peers in adjacent.values())
    if (channels // cell) % 2 == 0:
        assert disjoint
    return disjoint


def selected(pattern, window, position):
    if pattern == PATTERNS[0]:
        return [True, False]
    if pattern == PATTERNS[1]:
        return [window % 2 == 0, window % 2 != 0]
    value = (window + 2 * position) % 3
    return [[False, True], [position % 2 == 1] * 2, [True, False]][value]


def ids_for(cell, filler, phases, merged):
    groups = [phases] if merged or len(phases) == 1 else [[u] for u in phases]
    return [f"{cell}/{filler}/" + "".join(map(str, group)) for group in groups]


def feasible_parities(coefficients, count, upper):
    parent, parity = list(range(count)), [0] * count

    def find(a):
        if parent[a] == a:
            return a, 0
        root, shift = find(parent[a])
        parity[a] ^= shift
        parent[a] = root
        return root, parity[a]

    for (a, b), value in coefficients.items():
        if not value:
            continue
        wanted = int(value > 0) if upper else int(value < 0)
        ra, pa = find(a)
        rb, pb = find(b)
        if ra == rb:
            if pa ^ pb != wanted:
                return False
        else:
            parent[ra], parity[ra] = rb, pa ^ pb ^ wanted
    return True


def validate_comparison(case, geometry, native):
    cell, filler, pattern = geometry["specification"][3], case["filler"], case["pattern"]
    assert filler in ("ones", "zeros") and pattern in PATTERNS
    assert case["id"] == f'{geometry["id"]}/{filler}/{pattern}' and case["geometry"] == geometry["id"]
    deltas = []
    for phases in ((0, 0), (0, 1), (1, 0), (1, 1)):
        merged = sum(native[key]["bytes"] for key in ids_for(cell, filler, phases, True))
        split = sum(native[key]["bytes"] for key in ids_for(cell, filler, phases, False))
        deltas.append(merged - split)
    assert deltas[0] == deltas[3] == -16 and deltas[1] == deltas[2]
    factor = deltas[1] - deltas[0]
    assert factor == cell * (1 if filler == "ones" else 2)
    coefficients, kappa = defaultdict(int), 0
    for item in geometry["occurrences"]:
        if len(item["cells"]) == 2:
            left, right = selected(pattern, item["window"], item["position"])
            eta = int(left) - int(right)
            coefficients[tuple(sorted(item["cells"]))] += eta * factor
            kappa += eta * deltas[0]
    coefficients = {pair: value for pair, value in coefficients.items() if value}
    result = case["compiled"]
    assert result["weights"] == [[a, b, value // factor] for (a, b), value in sorted(coefficients.items())]
    bounds = [kappa + sum(min(value, 0) for value in coefficients.values()),
              kappa + sum(max(value, 0) for value in coefficients.values())]
    assert result["kappa"] == kappa and result["factor"] == factor and result["interval"] == bounds
    assert result["pair_quotient_disjoint"] == validate_geometry(geometry, geometry["id"])
    for upper, label in ((False, "lower"), (True, "upper")):
        witness = result[label + "_witness"]
        possible = feasible_parities(coefficients, geometry["count"], upper)
        assert (witness is not None) == possible
        if witness is not None:
            assert len(witness) == geometry["count"] and all(type(u) is int and u in (0, 1) for u in witness)
            assert kappa + sum(value * (witness[a] ^ witness[b]) for (a, b), value in coefficients.items()) == bounds[int(upper)]
        if result["pair_quotient_disjoint"]:
            assert possible


def validate_trace(trace, case, geometry, native):
    count = geometry["count"]
    _, width, channels, cell = geometry["specification"]
    sources = {"all0": [0] * count, "all1": [1] * count, "index-parity": [i % 2 for i in range(count)],
               "row-stripe": [(i // (channels // cell) // width) % 2 for i in range(count)],
               "mod3": [int(i % 3 == 0) for i in range(count)]}
    sources.update({label + "-witness": case["compiled"][label + "_witness"] for label in ("lower", "upper")
                    if case["compiled"][label + "_witness"] is not None})
    assert trace["case"] == case["id"] and trace["source"] in sources
    phases = trace["phases"]
    assert phases == sources[trace["source"]]
    actions, totals = [], [0, 0]
    for item in geometry["occurrences"]:
        values = [phases[i] for i in item["cells"]]
        row = []
        for p, merged in enumerate(selected(case["pattern"], item["window"], item["position"])):
            ids = ids_for(cell, case["filler"], values, merged)
            totals[p] += sum(native[key]["bytes"] for key in ids)
            row.append(ids)
        actions.append(row)
    assert trace["profile"] == dict(bytes=totals, difference=totals[0] - totals[1], actions=actions)
    result = case["compiled"]
    value = result["kappa"] + result["factor"] * sum(w * (phases[a] ^ phases[b]) for a, b, w in result["weights"])
    assert totals[0] - totals[1] == value and result["interval"][0] <= value <= result["interval"][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    read = lambda name: json.loads((directory / name).read_text())
    assert read("inputs.json") == dict(geometries=list(map(list, SPECS)), patterns=PATTERNS, fillers=["ones", "zeros"],
                                       header_bytes=16, code_bound=127, source_words=["427e", "427f"])
    native = {}
    for cell, filler in product((128, 256), ("ones", "zeros")):
        for size in (1, 2):
            for phases in product((0, 1), repeat=size):
                row = native_record(cell, filler, phases)
                native[row["id"]] = row
    (directory / "native.json").write_text(json.dumps(list(native.values()), separators=(",", ":")) + "\n")
    local = read("local-contracts.json")
    assert len(local) == len(native) == 24 and [row["id"] for row in local] == list(native)
    for row in local:
        actual = native[row["id"]]
        assert all(row[key] == actual[key] for key in ("cell", "filler", "phases", "bytes", "failed"))
    geometries, cases, traces = read("geometry.json"), read("comparisons.json"), read("traces.json")
    assert len(geometries) == 10 and len(cases) == 60
    for i, geometry in enumerate(geometries):
        validate_geometry(geometry, i)
    expected_cases = [f"{g}/{filler}/{pattern}" for g in range(10) for filler in ("ones", "zeros") for pattern in PATTERNS]
    assert [case["id"] for case in cases] == expected_cases
    by_id = {case["id"]: case for case in cases}
    expected_traces = []
    for case in cases:
        validate_comparison(case, geometries[case["geometry"]], native)
        labels = ["all0", "all1", "index-parity", "row-stripe", "mod3"]
        labels += [label + "-witness" for label in ("lower", "upper") if case["compiled"][label + "_witness"] is not None]
        expected_traces.extend((case["id"], label) for label in labels)
    assert [(row["case"], row["source"]) for row in traces] == expected_traces
    for trace in traces:
        case = by_id[trace["case"]]
        validate_trace(trace, case, geometries[case["geometry"]], native)
    rejected = []
    for label in ("sourcepair-alias", "score-coefficient", "profile-bytes", "cell-geometry-identity"):
        geometry, case, trace = copy.deepcopy(geometries[0]), copy.deepcopy(cases[0]), copy.deepcopy(traces[0])
        try:
            if label == "sourcepair-alias":
                geometry["occurrences"][0]["cells"][0] = 1
                validate_geometry(geometry, 0)
            elif label == "cell-geometry-identity":
                geometry["specification"][3] = 256
                validate_geometry(geometry, 0)
            elif label == "score-coefficient":
                case["compiled"]["weights"][0][2] += 1
                validate_comparison(case, geometry, native)
            else:
                trace["profile"]["bytes"][0] += 1
                validate_trace(trace, case, geometry, native)
        except AssertionError:
            rejected.append(label)
        else:
            raise AssertionError(f"Accepted corruption {label}")
    audit = dict(passed=True, geometries=10, comparisons=60, native_records=24, traces=len(traces),
                 source_occurrences=sum(len(g["occurrences"]) for g in geometries),
                 per_occurrence_profiles=sum(len(row["profile"]["actions"]) for row in traces),
                 disjoint_geometries=sum(validate_geometry(g, i) for i, g in enumerate(geometries)),
                 exact_lower_endpoints=sum(case["compiled"]["lower_witness"] is not None for case in cases),
                 exact_upper_endpoints=sum(case["compiled"]["upper_witness"] is not None for case in cases),
                 corruption_rejections=rejected,
                 forbidden_imports={name: name in sys.modules for name in
                                    ("packing_comparison", "probe_packing_comparison", "finite_window_feeder", "numpy", "torch")})
    assert not any(audit["forbidden_imports"].values())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
