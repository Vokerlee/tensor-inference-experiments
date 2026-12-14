"""Independent integer audit; imports neither observer nor fraction producer."""

import argparse
from collections import deque
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import traceback


CONTRACTS = (
    ("custom-p3-h3", 3, 3, 6), ("custom-p4-h3", 4, 3, 7),
    ("custom-p5-h3", 5, 3, 8), ("custom-p8-h3", 8, 3, 11),
    ("custom-p4-h2", 4, 2, 7), ("custom-p8-h7", 8, 7, 11),
    ("bf16-h3", 8, 3, 127),
)
ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dyadic(text):
    numerator, separator, denominator = str(text).partition("/")
    denominator = int(denominator) if separator else 1
    require(denominator > 0 and denominator & (denominator - 1) == 0, "Non-dyadic input")
    return int(numerator), -(denominator.bit_length() - 1)


def add(left, right):
    exponent = min(left[1], right[1])
    return ((left[0] << (left[1] - exponent)) + (right[0] << (right[1] - exponent)), exponent)


def compare(left, right):
    a, _ = add(left, (-right[0], right[1]))
    return (a > 0) - (a < 0)


class IntegerNative:
    def __init__(self, precision, bias, lower_power):
        self.precision, self.bias, self.lower_power = precision, bias, lower_power
        self.hidden = 1 << (precision - 1)
        self.unit = bias * self.hidden
        self.lower = (bias - lower_power) * self.hidden
        self.upper = (bias - 1) * self.hidden

    def decode(self, word):
        require(isinstance(word, int) and 0 <= word <= self.unit, "Invalid native word")
        field, fraction = divmod(word, self.hidden)
        return (fraction if field == 0 else fraction + self.hidden,
                max(field, 1) - self.bias - self.precision + 1)

    def rounded(self, value):
        significand, exponent = value
        require(significand >= 0 and compare(value, (1, 0)) <= 0, "Native domain violation")
        if significand == 0:
            return 0
        leading = significand.bit_length() - 1 + exponent
        quantum = max(leading - self.precision + 1, 2 - self.bias - self.precision)
        shift = quantum - exponent
        if shift > 0:
            quotient, remainder = divmod(significand, 1 << shift)
            twice = remainder << 1
            quotient += twice > (1 << shift) or (twice == (1 << shift) and quotient & 1)
        else:
            quotient = significand << -shift
        if quotient < self.hidden:
            return quotient
        top = quotient.bit_length() - 1
        normalized = quotient >> (top - self.precision + 1)
        field = top + quantum + self.bias
        return field * self.hidden + normalized - self.hidden

    def half(self, word):
        mantissa, exponent = self.decode(word)
        return self.rounded((mantissa, exponent - 1))

    def step(self, word, mode, observation):
        right = self.rounded(observation)
        require(compare(self.decode(right), observation) == 0, "Observation is not a native source value")
        result = self.rounded(add(self.decode(self.half(word)), self.decode(self.half(right))))
        if result <= self.lower:
            mode = 0
        elif result >= self.upper:
            mode = 1
        return result, mode

    def proper(self, word, mode):
        return word < self.upper if mode == 0 else word > self.lower

    def observation_class(self, word):
        return next(index for index in range(self.precision + 1)
                    if word <= (self.bias + index - self.precision) * self.hidden)


def stable_partition(outputs, edges):
    labels = list(outputs)
    rounds = 0
    while True:
        codes, refined = {}, []
        for index, successors in enumerate(edges):
            signature = (labels[index], *(labels[next_index] for next_index in successors))
            refined.append(codes.setdefault(signature, len(codes)))
        rounds += 1
        if len(codes) == len(set(labels)):
            return refined, rounds
        labels = refined


def check_classes(keys, outputs, labels):
    forward, backward = {}, {}
    for index, (key, output, label) in enumerate(zip(keys, outputs, labels)):
        require(forward.setdefault(key, (output, label)) == (output, label),
                f"Candidate class merges distinguishable states at row {index}")
        require(backward.setdefault(label, key) == key,
                f"Candidate class is finer than the minimum at row {index}")


def audit_graph(graph, class_key=None):
    name, p, h, bias = (graph[field] for field in ("name", "precision", "lower_power", "bias"))
    native = IntegerNative(p, bias, h)
    rows = graph["rows"]
    expected = [(word, mode) for word in range(native.unit + 1)
                for mode in (0, 1) if native.proper(word, mode)]
    require([(row[0], row[1]) for row in rows] == expected, "Incomplete or reordered native domain")
    indices = {key: index for index, key in enumerate(expected)}
    edges = []
    for index, row in enumerate(rows):
        require(len(row) == 11 and all(isinstance(item, int) for item in row), "Invalid graph row")
        require(row[2] == native.observation_class(row[0]), "Wrong initial magnitude class")
        successors = []
        for bit, offset in ((0, 3), (1, 7)):
            actual = native.step(row[0], row[1], (bit, 0))
            require(tuple(row[offset:offset + 2]) == actual,
                    f"Native transition mismatch at {name} row {index} input {bit}")
            destination = indices[actual]
            require(row[offset + 2:offset + 4] == [rows[destination][2], actual[1]],
                    f"Observer transition mismatch at {name} row {index} input {bit}")
            successors.append(destination)
        edges.append(successors)
    outputs = [row[1] for row in rows]
    labels, rounds = stable_partition(outputs, edges)
    keys = [class_key(row, native) if class_key else (row[2], row[1]) for row in rows]
    check_classes(keys, outputs, labels)
    require(len(set(labels)) == p + h, "Proper-state minimum prediction failed")
    visited, queue = {indices[(0, 0)]}, deque([indices[(0, 0)]])
    while queue:
        for successor in edges[queue.popleft()]:
            if successor not in visited:
                visited.add(successor)
                queue.append(successor)
    reachable = sorted(visited)
    renumber = {old: new for new, old in enumerate(reachable)}
    zero_labels, zero_rounds = stable_partition(
        [outputs[index] for index in reachable],
        [[renumber[target] for target in edges[index]] for index in reachable])
    check_classes([keys[index] for index in reachable], [outputs[index] for index in reachable], zero_labels)
    require(len(set(zero_labels)) == p + 1, "Zero-start minimum prediction failed")
    return dict(name=name, states=len(rows), transitions=2 * len(rows), minimum=len(set(labels)),
                rounds=rounds, partition=labels, zero_reachable=reachable,
                zero_partition=zero_labels, zero_minimum=len(set(zero_labels)), zero_rounds=zero_rounds)


def replay(native, initial, observations, recorded, *, observer=False):
    word, mode = initial
    require(recorded[0][:2] == [word, mode], "Initial trace mismatch")
    require(len(recorded) == len(observations) + 1, "Missing trace states")
    for offset, observation in enumerate(observations, 1):
        word, mode = native.step(word, mode, observation)
        require(recorded[offset][:2] == [word, mode], f"Trace mismatch at step {offset}")
    if observer:
        for row in recorded:
            require(len(row) == 4 and row[1] == row[3], "Observer trace mode mismatch")
            require(row[2] == native.observation_class(row[0]), "Observer trace magnitude mismatch")
    return word, mode


def audit_fp32(data):
    require([data[key] for key in ("precision", "lower_power", "bias")] == [24, 3, 127], "FP32 contract changed")
    native = IntegerNative(24, 127, 3)
    representatives = data["representatives"]
    require(len(representatives) == 27 and len(set(map(tuple, representatives))) == 27, "Missing proper representatives")
    for word, mode in representatives:
        native.decode(word)
        require(native.proper(word, mode), "Improper FP32 representative")
    expected_classes = {(index, 0) for index in range(24)} | {(index, 1) for index in (22, 23, 24)}
    require({(native.observation_class(word), mode) for word, mode in representatives} == expected_classes,
            "Incomplete FP32 observer-class coverage")
    expected_pairs = list(combinations(range(27), 2))
    require([tuple(item["pair"]) for item in data["witnesses"]] == expected_pairs, "Missing distinguishing pair")
    steps = 0
    for witness in data["witnesses"]:
        observations = witness["observations"]
        require(all(bit in (0, 1) for bit in observations), "Nonbinary lower witness")
        final = []
        for side, index in enumerate(witness["pair"]):
            initial = representatives[index]
            final.append(replay(native, initial, [(bit, 0) for bit in observations], witness["paths"][side], observer=True))
            real = witness["real_paths"][side]
            value, mode = native.decode(initial[0]), initial[1]
            require(len(real) == len(observations) + 1, "Missing exact-real states")
            for step in range(len(real)):
                require(compare(dyadic(real[step][0]), value) == 0 and real[step][1] == mode, "Real trace mismatch")
                if step < len(observations):
                    numerator, exponent = add(value, (observations[step], 0))
                    value = numerator, exponent - 1
                    if compare(value, (1, -3)) <= 0:
                        mode = 0
                    elif compare(value, (1, -1)) >= 0:
                        mode = 1
            steps += len(observations)
        require(final[0][1] != final[1][1], "Suffix does not distinguish its pair")
    return dict(representatives=27, pairs=len(expected_pairs), native_steps=steps,
                scope="finite lower witnesses and real traces; not exhaustive FP32 upper verification")


def audit_controls(data):
    require([(entry["precision"], entry["bias"]) for entry in data["expansion"]] == [(8, 127), (24, 127)], "Expansion contracts changed")
    expanded_modes = []
    for entry in data["expansion"]:
        native = IntegerNative(entry["precision"], 127, 3)
        p = native.precision
        prefixes = [[1] + [0] * (p - 2) + [1, 0], [0, 1] + [0] * (p - 3) + [1, 0]]
        require(entry["prefixes"] == prefixes, "Changed expansion prefixes")
        for side in range(2):
            final = replay(native, [0, 0], [(bit, 0) for bit in prefixes[side]], entry["paths"][side], observer=True)
            replay(native, final, [(1, -2), (0, 0)], entry["tails"][side])
        require(entry["paths"][0][-1][2:] == entry["paths"][1][-1][2:], "Missing observer collision")
        modes = [tail[-1][1] for tail in entry["tails"]]
        require(modes == [0, 1] and bool(entry["refusal"]), "Missing expanded-alphabet failure/refusal")
        expanded_modes.append(modes)
    native = IntegerNative(24, 127, 3)
    require(len(data["generator"]) == 7, "Missing canonical generator edges")
    for edge in data["generator"]:
        actual = native.step(*edge["initial"], dyadic(edge["observation"]))
        require(list(actual) == edge["result"] == edge["expected"], "Canonical generator edge failed")
    replay(native, [0, 0], [(1, 0), (0, 0), (0, 0), (7, -3), (0, 0), (0, 0)], data["rich_110110"])
    require([row[1] for row in data["rich_110110"]][1:] == [1, 1, 0, 1, 1, 0], "Rich word not realized")
    require([entry["observations"] for entry in data["binary_six"]] == list(map(list, product((0, 1), repeat=6))), "Incomplete binary six-word control")
    for entry in data["binary_six"]:
        replay(native, [0, 0], [(bit, 0) for bit in entry["observations"]], entry["path"])
        require([row[1] for row in entry["path"]][1:] != [1, 1, 0, 1, 1, 0], "Binary impossible word realized")
    return dict(expansion_modes=expanded_modes, canonical_edges=7, complete_six_bit_sources=64)


def audit_faults(graph, controls):
    records = []

    def rejected(name, description, operation):
        try:
            operation()
        except ValueError as error:
            records.append(dict(name=name, mutation=description, rejection=str(error)))
        else:
            raise ValueError("Fault was not rejected: " + name)

    def mutate(name, select, field, change):
        altered = deepcopy(graph)
        native = IntegerNative(graph["precision"], graph["bias"], graph["lower_power"])
        index = next(i for i, row in enumerate(altered["rows"]) if select(row, native))
        before = altered["rows"][index][field]
        altered["rows"][index][field] = change(before, native)
        rejected(name, dict(row=index, input=altered["rows"][index][:3], field=field,
                            before=before, after=altered["rows"][index][field]), lambda: audit_graph(altered))

    mutate("floor-exponent", lambda row, n: row[0] == n.rounded((3, -3)) and row[1] == 0,
           2, lambda old, n: old - 1)
    mutate("strict-midpoint", lambda row, n: row[0] == n.rounded((1, -n.precision)) and row[1] == 0,
           9, lambda old, n: n.precision)
    rejected("dropped-mode", "Use only magnitude, discarding the proper initial retained mode",
             lambda: audit_graph(graph, class_key=lambda row, n: (row[2], 0)))
    mutate("strict-lower-guard", lambda row, n: row[0] == n.rounded((1, 1 - n.lower_power)) and row[1] == 1,
           4, lambda old, n: 1)
    rejected("false-expanded-success", dict(claimed_modes=[0, 0], true_modes=controls["expansion"][0]["tails"]),
             lambda: require(all(tail[-1][1] == 0 for tail in controls["expansion"][0]["tails"]), "One binary-state collision has two different expanded-input outputs"))

    def real_key(row, native):
        if row[1] == 0:
            return ("Z" if row[0] == 0 else "L",)
        remaining = next(k for k in range(1, native.lower_power + 1)
                         if row[0] <= native.rounded((1, k - native.lower_power)))
        return ("H", remaining)

    rejected("real-observer-for-native", "Use the h+2 real zero/positive/countdown classes",
             lambda: audit_graph(graph, class_key=real_key))
    mutate("native-transition-word", lambda row, n: row[0] == 0, 3, lambda old, n: old + 1)
    require(len(records) == 7, "Missing fault controls")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.relative_to(ROOT / "results")
    report = {"kind": "independent integer arithmetic and native graph minimization", "status": "RUNNING"}
    try:
        sources = json.loads((directory / "sources.json").read_text())
        require(sources["protocol_sha256"] == args.protocol_sha256, "Protocol binding mismatch")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        require(sources["revision"] == revision, "Source revision mismatch")
        expected_files = {"scripts/binary_filter_observer.py", "scripts/filter_fraction_reference.py",
                          "scripts/probe_binary_filter_observer.py", "scripts/audit_binary_filter_observer.py",
                          "tests/test_binary_filter_observer.py", ".github/workflows/binary-filter-observer.yml",
                          "scripts/research_log_capsule.py"}
        require(set(sources["files"]) == expected_files, "Incomplete source binding")
        for name, digest in sources["files"].items():
            require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "Source bytes changed: " + name)
        graphs = json.loads((directory / "graphs.json").read_text())["contracts"]
        require([tuple(graph[key] for key in ("name", "precision", "lower_power", "bias")) for graph in graphs] == list(CONTRACTS), "Frozen contracts changed")
        report["contracts"] = [audit_graph(graph) for graph in graphs]
        report["fp32"] = audit_fp32(json.loads((directory / "fp32-witnesses.json").read_text()))
        controls = json.loads((directory / "alphabet-controls.json").read_text())
        report["controls"] = audit_controls(controls)
        report["faults"] = audit_faults(graphs[3], controls)
        report["status"] = "PASSED"
        report["scope"] = "seven complete native domains; finite FP32 witnesses; no speed, energy or network-quality claim"
    except Exception as error:
        report["status"] = "FAILED"
        report["first_failure"] = str(error)
        (directory / "oracle-audit.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
        traceback.print_exc()
        raise
    (directory / "oracle-audit.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(json.dumps({"status": report["status"], "native_states": sum(item["states"] for item in report["contracts"]),
                      "fp32_pairs": report["fp32"]["pairs"], "rejected_faults": len(report["faults"])}))


if __name__ == "__main__":
    main()
