"""Independent policy enumeration and integer/dyadic native-word verification.

No controller, compiler, or producer imports. Only unchanged independent
bitfield and rounding primitives are shared with an earlier auditor.
"""

import argparse
import base64
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct

from audit_segmented_radix_returns import fp8, fp32, power, require, rn_integer


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def menu(states):
    return [(lower, upper) for lower in range(states) for upper in range(lower, states)]


def inside(point, interval):
    return interval[0] <= point <= interval[1]


def project(point, interval):
    if point < interval[0]:
        return interval[0]
    if point > interval[1]:
        return interval[1]
    return point


def movement(path, metric, initial=0):
    previous, total = initial, 0
    for point in path:
        total += abs(point - previous) if metric == "line" else int(point != previous)
        previous = point
    return total


def median_replay(requests):
    resident, phase, intersection = 0, 0, None
    path, phases, intersections = [], [], []
    for lower, upper in requests:
        if intersection is None:
            intersection, phase = [lower, upper], 1
        else:
            common = [max(lower, intersection[0]), min(upper, intersection[1])]
            if common[0] > common[1]:
                phase += 1
                intersection = [lower, upper]
            else:
                intersection = common
        if not inside(resident, intersection):
            resident = sum(intersection) // 2
        path.append(resident)
        phases.append(phase)
        intersections.append(intersection[:])
    return path, phases, intersections


def hard_minimum(requests, metric):
    paths = product(*(range(lower, upper + 1) for lower, upper in requests))
    return min(movement(path, metric) for path in paths)


def soft_cost(requests, path, move, restore):
    return move * movement(path, "flat") + restore * sum(
        not inside(state, request) for state, request in zip(path, requests, strict=True))


def audit_hard(row):
    indices, projected, medians, phases, intersections, line, flat = row
    requests = [menu(4)[index] for index in indices]
    require(len(projected) == len(requests), "Projection path length")
    previous = 0
    for request, state in zip(requests, projected, strict=True):
        require(state == project(previous, request), "Projection used a different request/state")
        previous = state
    require((medians, phases, intersections) == median_replay(requests), "Median phase/intersection replay")
    for metric, record in (("line", line), ("flat", flat)):
        p_cost, m_cost, optimum, path = record
        require(len(path) == len(requests) and all(inside(state, request)
                for state, request in zip(path, requests, strict=True)), "Hard oracle path legality")
        require(p_cost == movement(projected, metric) and m_cost == movement(medians, metric),
                "Transition metric/cost mismatch")
        require(optimum == movement(path, metric) == hard_minimum(requests, metric), "Hard path enumeration")
    require(line[0] == line[2], "Projection not line-optimal in corpus")
    require(flat[1] <= 3 * (flat[2] + 1), "Finite median bound failed")


def audit_soft(row):
    indices, move, restore, cost, path = row
    requests = [menu(3)[index] for index in indices]
    require(len(path) == len(requests) and all(type(state) is int and 0 <= state < 3 for state in path),
            "Soft oracle path legality")
    optimum = min(soft_cost(requests, candidate, move, restore)
                  for candidate in product(range(3), repeat=len(requests)))
    require(cost == optimum == soft_cost(requests, path, move, restore), "Independent soft path enumeration")


def audit_rental(row):
    move, restore, horizon = row["move"], row["restore"], row["horizon"]
    resident, paid, cost, switches, restorations, path = 0, 0, 0, 0, 0, []
    for _ in range(horizon):
        if resident == 0:
            if restore and paid + restore >= move:
                resident, cost, switches = 1, cost + move, switches + 1
            else:
                paid, cost, restorations = paid + restore, cost + restore, restorations + 1
        path.append([resident, max(1, resident)])
    require(row["path"] == path and row["cost"] == cost, "Rental state/cost replay")
    require(row["switches"] == switches and row["restorations"] == restorations, "Rental event counts")
    require(cost <= 2 * min(horizon * restore, move), "Constant-interval bound")


def read_bf16(text, size):
    raw = base64.b64decode(text, validate=True)
    require(len(raw) == 2 * size, "BF16 frame size")
    return [fp32(value[0] << 16) for value in struct.iter_unpack("<H", raw)]


def read_e4(text, size):
    raw = base64.b64decode(text, validate=True)
    require(len(raw) == size, "E4 frame size")
    require(all(8 <= (code & 127) < 127 for code in raw), "Non-normal E4 operand")
    return [fp8(code, "e4m3fn", True) for code in raw]


def dyadic_dot(left, right, words):
    """Replay every multiply/add on one exact dyadic grid with FP32 RNE.

    Common-grid integer RNE is valid here because all nonzero intermediates
    stay in the normal FP32 range. That premise is checked, not assumed for
    arbitrary evidence or for general floating-point gauge transformations.
    """
    require(len(right) == len(left) * 128 and len(words) == 128, "Whole native return required")
    left_denominator = max(value.denominator for value in left)
    right_denominator = max(value.denominator for value in right)
    quantum = Fraction(1, left_denominator * right_denominator)
    minimum = power(-126) / quantum
    maximum = power(128) / quantum
    minimum_integer = (minimum.numerator + minimum.denominator - 1) // minimum.denominator
    maximum_integer = (maximum.numerator + maximum.denominator - 1) // maximum.denominator
    lhs = [int(value * left_denominator) for value in left]
    rhs = [int(value * right_denominator) for value in right]
    for column, encoded in enumerate(words):
        accumulator = 0
        for index, value in enumerate(lhs):
            term = rn_integer(value * rhs[index * 128 + column])
            accumulator = rn_integer(accumulator + term)
            for number in (term, accumulator):
                require(number == 0 or minimum_integer <= abs(number) < maximum_integer,
                        "Common-grid replay left normal FP32 range")
        require(fp32(encoded) == accumulator * quantum, "Native FP32 product/add return mismatch")


class NativeAudit:
    def __init__(self, directory):
        self.directory = directory
        self.registry = json.loads((directory / "registry.json").read_text())
        self.objects, self.decoded_rhs = {}, {}
        for identifier in self.registry["objects"]:
            raw = (directory / "objects" / (identifier + ".json")).read_bytes()
            require(sha256(raw).hexdigest() == identifier, "Object content binding")
            self.objects[identifier] = json.loads(raw)
        require(len(self.objects) == len(self.registry["objects"]), "Duplicate object registry key")
        require(len(self.registry["e4_rhs"]) == 15 and len(self.registry["bf16_rhs"]) == 2,
                "Complete RHS inventory")

    def rhs(self, record):
        kind = record["kind"]
        if kind == "e4_rhs":
            resident = record["resident"]
            require(type(resident) is int and 0 <= resident < 15, "RHS resident menu")
            values = read_e4(record["base64"], 256 * 128)
            start, magnitude = 0, power(resident - 6)
        else:
            require(kind == "bf16_rhs" and record["start"] in (0, 128), "Reference RHS contract")
            start, magnitude = record["start"], power(-6)
            values = read_bf16(record["base64"], 128 * 128)
        for position, value in enumerate(values):
            index, column = divmod(position, 128)
            sign = -1 if bin((index + start) & column).count("1") % 2 else 1
            require(value == sign * magnitude, "Declared original/prepared RHS coefficient")
        return values

    def source(self, record):
        require(record["kind"] == "source", "Source object kind")
        vector = read_bf16(record["lhs_bf16_base64"], 256)
        interval = record["interval"]
        if interval is None:
            high, low = power(23), power(8)
        else:
            lower, upper = interval
            require(0 <= lower <= upper <= 14, "Source interval menu")
            high, low = power(lower + 8), power(upper - 6)
        for index, value in enumerate(vector):
            selector = (index * (17 + 3 * index) + 7 * (index // 4)) % 11
            require(value == (high if selector < 5 else low), "Original source generation")
        require(len(record["references"]) == 2, "Missing complete BF16 reference")
        returns = []
        for tile, identifier in enumerate(record["references"]):
            frame = self.objects[identifier]
            require(frame["kind"] == "bf16_reference" and frame["rhs"] == self.registry["bf16_rhs"][tile],
                    "BF16 reference binding")
            left = read_bf16(frame["lhs_base64"], 128)
            require(left == vector[tile * 128:(tile + 1) * 128], "BF16 source tile binding")
            dyadic_dot(left, self.decoded_rhs[frame["rhs"]], frame["output_words"])
            returns.append([fp32(value) for value in frame["output_words"]])
        require(len(record["output_words"]) == 128, "Merged reference width")
        for column, encoded in enumerate(record["output_words"]):
            value = returns[0][column] + returns[1][column]
            require(fp32(encoded) == value, "Explicit reference merge; exact-grid premise failed")
        return vector

    def candidate(self, record):
        source = self.objects[record["source"]]
        require(source["kind"] == "source" and source["interval"] is not None, "Candidate source binding")
        resident, emitted = record["resident"], record["emitted"]
        require(type(resident) is int and 0 <= resident < 15 and inside(emitted, source["interval"]),
                "Candidate resident/emitted legality")
        require(record["rhs"] == self.registry["e4_rhs"][resident], "Resident RHS binding")
        require(record["restoration_exponent"] == emitted - resident, "Restoration exponent")
        vector = read_bf16(source["lhs_bf16_base64"], 256)
        left = read_e4(record["lhs_base64"], 256)
        require(all(code == value * power(-emitted) for code, value in zip(left, vector, strict=True)),
                "Exact source-to-native code binding")
        dyadic_dot(left, self.decoded_rhs[record["rhs"]], record["output_words"])
        require(len(record["restored_words"]) == 128, "Complete restored output required")
        for native, restored, reference in zip(record["output_words"], record["restored_words"],
                                                source["output_words"], strict=True):
            require(fp32(restored) == fp32(native) * power(emitted - resident) == fp32(reference),
                    "Output restoration/reference mismatch")
            require(restored == reference, "Restoration must agree bit-for-bit including zero")

    def run(self):
        for identifier in self.registry["e4_rhs"] + self.registry["bf16_rhs"]:
            self.decoded_rhs[identifier] = self.rhs(self.objects[identifier])
        require([self.objects[item]["resident"] for item in self.registry["e4_rhs"]] == list(range(15)),
                "RHS bank ordering")
        sources = [record for record in self.objects.values() if record["kind"] == "source"]
        for record in sources:
            self.source(record)
        candidates = [record for record in self.objects.values() if record["kind"] == "candidate"]
        require(len(candidates) == self.registry["candidates"], "Candidate inventory")
        for record in candidates:
            self.candidate(record)
        return dict(sources=len(sources), candidates=len(candidates),
                    candidate_words=128 * len(candidates), reference_words=256 * len(sources))

    def trace(self, requests, trace):
        previous, total = 0, 0
        require(len(requests) == len(trace["steps"]), "Directed trace horizon")
        for interval, step in zip(requests, trace["steps"], strict=True):
            resident, emitted = step["resident"], step["emitted"]
            require(emitted == project(resident, interval), "Directed input-scale decision")
            require(step["setup"] == int(resident != previous) and
                    step["restoration"] == int(resident != emitted), "Directed event counts")
            frame = self.objects[step["frame"]]
            require(frame["kind"] == "candidate" and frame["resident"] == resident and
                    frame["emitted"] == emitted, "Directed native frame/state binding")
            require(self.objects[frame["source"]]["interval"] == interval, "Directed request/source binding")
            total += trace["move"] * step["setup"] + trace["restore"] * step["restoration"]
            previous = resident
        require(total == trace["cost"], "Directed cost replay")
        return [step["resident"] for step in trace["steps"]]


def audit_admission(rows):
    require([row["interval"] for row in rows] == [list(pair) for pair in menu(15)], "Admission corpus")
    normal = {fp8(code, "e4m3fn", True) for code in range(256) if 8 <= (code & 127) < 127}
    for row in rows:
        lower, upper = row["interval"]
        values = [power(lower + 8), power(upper - 6)]
        membership = [all(value * power(-scale) in normal for value in values) for scale in range(15)]
        require(row["admitted"] == membership == [lower <= scale <= upper for scale in range(15)],
                "Independent normal codebook admission")
    require(all(not (power(23 - scale) in normal and power(8 - scale) in normal)
                for scale in range(15)), "Empty-interval negative")


def audit_directed(native, records):
    d1, d2, short, long, d4, empty = records
    expected_nested = [[lower, 14] for lower in range(1, 15)]
    require(d1["intervals"] == d4["intervals"] == expected_nested, "Nested directed inputs")
    for record in (d1, d2):
        requests = record["intervals"]
        projected = native.trace(requests, record["projection"])
        previous = 0
        for request, resident in zip(requests, projected, strict=True):
            require(resident == project(previous, request), "Directed projection")
            previous = resident
        median = native.trace(requests, record["median"])
        require((median, record["phases"], record["intersections"]) == median_replay(requests),
                "Directed median phases")
    for name in ("flat_oracle", "line_oracle", "fixed_rhs"):
        native.trace(expected_nested, d1[name])
    require([d1[key]["cost"] for key in ("projection", "median", "flat_oracle")] == [14, 4, 1],
            "D1 flat setup counts")
    require(movement([step["resident"] for step in d1["line_oracle"]["steps"]], "line") == 14,
            "D1 line optimum")
    require(d1["fixed_rhs"]["cost"] == 14, "Fixed RHS restoration baseline")
    require(movement([row["resident"] for row in d2["projection"]["steps"]], "line") == 1 and
            movement([row["resident"] for row in d2["median"]["steps"]], "line") == 7,
            "D2 metric separation")
    for record, horizon in ((short, 12), (long, 32)):
        require(record["horizon"] == horizon and record["intervals"] == [[4, 10]] * horizon,
                "Fixed-request directed corpus")
        for key in ("threshold", "fixed_rhs", "soft_oracle"):
            native.trace(record["intervals"], record[key])
        require([step["resident"] for step in record["threshold"]["steps"]] == [0] * 7 + [7] * (horizon - 7),
                "Unknown-horizon threshold replay")
        require(record["threshold"]["cost"] == 15 and record["fixed_rhs"]["cost"] == horizon and
                record["soft_oracle"]["cost"] == 8, "Short loss / long benefit controls")
    native.trace(expected_nested, d4["local_closest_purchase"])
    native.trace(expected_nested, d4["soft_oracle"])
    require(d4["native_request_source"] == "D1.json", "Explicit directed native reuse binding")
    require(d4["local_closest_purchase"]["cost"] == 14 and d4["soft_oracle"]["cost"] == 1,
            "Changing-episode counterexample")
    require(d4["global_two_competitive"] is False, "False global episode composition claim")
    require(empty["candidate"] is None and empty["refusal"] == "no normal E4 scale" and
            empty["outside_nonempty_request_theorem"] is True and
            native.objects[empty["source"]]["interval"] is None, "BF16-only refusal binding")


def reject(label, operation):
    try:
        operation()
    except (ValueError, KeyError, TypeError, IndexError):
        return label
    raise ValueError("Corruption accepted: " + label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    directory = args.directory
    read = lambda name: json.loads((directory / name).read_text())
    report = dict(status="started", protocol_sha256=args.protocol_sha256)
    try:
        manifest = read("manifest.json")
        require(manifest["status"] == "complete" and manifest["protocol_sha256"] == args.protocol_sha256,
                "Complete producer/protocol binding")
        hard_count, metric_fault = 0, None
        with (directory / "hard.jsonl").open() as source:
            for length in range(1, 5):
                for indices in product(range(10), repeat=length):
                    row = json.loads(next(source))
                    require(row[0] == list(indices), "Missing/reordered hard profile")
                    audit_hard(row)
                    hard_count += 1
                    if row[5][0] != row[6][0] and metric_fault is None:
                        metric_fault = deepcopy(row)
            require(not source.read(), "Unexpected extra hard profiles")
        soft_count = 0
        with (directory / "soft.jsonl").open() as source:
            for length in range(1, 4):
                for indices in product(range(6), repeat=length):
                    for move, restore in ((0, 1), (1, 0), (1, 1), (8, 1)):
                        row = json.loads(next(source))
                        require(row[:3] == [list(indices), move, restore], "Missing/reordered soft profile")
                        audit_soft(row)
                        soft_count += 1
            require(not source.read(), "Unexpected extra soft profiles")
        rentals = read("rental.json")
        expected = [(move, restore, horizon) for move, restore in ((8, 1), (0, 1), (8, 0), (0, 0))
                    for horizon in range(1, 17)]
        require([(row["move"], row["restore"], row["horizon"]) for row in rentals] == expected,
                "Rental corpus coverage")
        for row in rentals:
            audit_rental(row)
        audit_admission(read("admission.json"))
        native = NativeAudit(directory)
        report["native"] = native.run()
        directed = [read(name) for name in ("D1.json", "D2.json", "D3-12.json", "D3-32.json", "D4.json", "D5.json")]
        audit_directed(native, directed)
        faults = []
        row = deepcopy(metric_fault)
        row[4][0][0] = -1
        faults.append(reject("phase_intersection", lambda: audit_hard(row)))
        row = deepcopy(metric_fault)
        row[5] = deepcopy(row[6])
        faults.append(reject("wrong_metric", lambda: audit_hard(row)))
        candidate = next(record for record in native.objects.values() if record["kind"] == "candidate")
        altered = deepcopy(candidate)
        altered["resident"] = (altered["resident"] + 1) % 15
        faults.append(reject("resident_state", lambda: native.candidate(altered)))
        altered = deepcopy(candidate)
        altered["restoration_exponent"] += 1
        faults.append(reject("restoration_exponent", lambda: native.candidate(altered)))
        rhs = deepcopy(native.objects[native.registry["e4_rhs"][0]])
        raw = bytearray(base64.b64decode(rhs["base64"]))
        raw[0] ^= 128
        rhs["base64"] = base64.b64encode(raw).decode()
        faults.append(reject("rhs_byte", lambda: native.rhs(rhs)))
        altered = deepcopy(candidate)
        altered["restored_words"][0] ^= 1
        faults.append(reject("restored_word", lambda: native.candidate(altered)))
        source = deepcopy(native.objects[candidate["source"]])
        source["references"].pop()
        faults.append(reject("missing_reference", lambda: native.source(source)))
        changed = deepcopy(directed)
        changed[4]["global_two_competitive"] = True
        faults.append(reject("false_global_two_composition", lambda: audit_directed(native, changed)))
        report.update(status="passed", hard_profiles=hard_count, soft_profiles=soft_count,
                      rental_profiles=len(rentals), admission_checks=1800, rejected_corruptions=faults,
                      device_time_or_energy="not measured", general_proofs="HAND; finite checks only")
        print(canonical(report), flush=True)
    except Exception as error:
        report.update(status="failed", audit_error=repr(error))
        raise
    finally:
        (directory / "audit.json").write_text(canonical(report) + "\n")


if __name__ == "__main__":
    main()
