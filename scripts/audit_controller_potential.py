"""Independent exact audit; imports neither controller helper nor producer."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GAPS = (0, 1, 2, 3, 7, 8, 15, 16, 31, 255, 256, 1023, 32767, 65535)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(pair):
    require(len(pair) == 2 and all(type(v) is int for v in pair) and pair[1] > 0,
            "malformed rational value")
    return Fraction(*pair)


def reference(state, observation, rule, phase=0, coin=0):
    value = Fraction(state + observation, 2)
    lower = value.numerator // value.denominator
    if rule == "nearest-even":
        return round(value)
    if rule == "floor":
        return lower
    if rule == "ceiling":
        return -((-value.numerator) // value.denominator)
    return lower if value.denominator == 1 else lower + (phase if rule == "alternating" else coin)


def audit_kernel(data):
    require(data["columns"] == ["state", "input", "nearest-even", "floor", "ceiling",
                                "alternating0", "alternating1", "coin0", "coin1"], "kernel schema changed")
    expected = []
    for x, y in product(range(16), repeat=2):
        expected.append([x, y, *[reference(x, y, rule) for rule in
                                 ("nearest-even", "floor", "ceiling")],
                         reference(x, y, "alternating", phase=0),
                         reference(x, y, "alternating", phase=1),
                         reference(x, y, "stochastic", coin=0),
                         reference(x, y, "stochastic", coin=1)])
    require(data["rows"] == expected, "native integer kernel or coverage mismatch")
    return {(row[0], row[1]): row[-2:] for row in expected}


def audit_potentials(data):
    require(data["maximum"] == 65535 and len(data["h"]) == 65536, "potential domain changed")
    values = [Fraction(0), Fraction(2)]
    for d in range(2, 65536):
        values.append(1 + (values[d // 2] + values[(d + 1) // 2]) / 2)
    require([fraction(row) for row in data["h"]] == values, "independent first-step recurrence failed")
    for event in range(65536):
        expected = values[event] - int(event > 0)
        actual = (values[event // 2] + values[(event + 1) // 2]) / 2
        require(actual == expected, "sharp injection first-step identity failed")
    return values


def audit_joint(data, kernel, values):
    digest, histogram = sha256(), Counter()
    for x, other, y, other_y in product(range(16), repeat=4):
        d, e = abs(x - other), abs(y - other_y)
        gaps = [abs(kernel[x, y][coin] - kernel[other, other_y][coin]) for coin in (0, 1)]
        if y == other_y:
            require(sorted(gaps) == [d // 2, (d + 1) // 2], "common-input gap law failed")
        slack = values[d] - int(d > 0) + values[e] - int(e > 0) - sum(values[v] for v in gaps) / 2
        require(slack >= 0, "coupled input-event drift failed")
        row = [x, other, y, other_y, d, e, *gaps, slack.numerator, slack.denominator]
        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
        histogram[str(slack)] += 1
    require(data["quadruples"] == 65536 and data["joint_row_sha256"] == digest.hexdigest(),
            "complete joint-row digest mismatch")
    require(data["drift_slack_histogram"] == dict(histogram), "joint slack statistics mismatch")


def audit_traces(data, values):
    require([item["initial_gap"] for item in data] == list(GAPS), "trace initial-gap coverage changed")
    for item in data:
        initial = item["initial_gap"]
        require(len(item["records"]) == 65, "trace horizon changed")
        law, occupation = {initial: Fraction(1)}, Fraction(0)
        for step, row in enumerate(item["records"]):
            recorded = {d: Fraction(n, den) for d, n, den in row["law"]}
            require(row["step"] == step and len(recorded) == len(row["law"]) and recorded == law,
                    "complete probability propagation mismatch")
            survival = sum(p for d, p in law.items() if d != 0)
            remaining = sum(p * values[d] for d, p in law.items())
            require(fraction(row["survival"]) == survival and fraction(row["occupation_before"]) == occupation,
                    "survival/occupation mismatch")
            require(fraction(row["remaining"]) == remaining and occupation + remaining == values[initial],
                    "potential accounting mismatch")
            require(sum(p * d for d, p in law.items()) == Fraction(initial, 2**step), "gap moment mismatch")
            occupation += survival
            successor = defaultdict(Fraction)
            for d, probability in law.items():
                for coin in (0, 1):
                    successor[reference(d, 0, "stochastic", coin=coin)] += probability / 2
            law = dict(successor)


def audit_controls(data):
    specs = (("nearest-even", [0, 2], [1] * 8, 1), ("floor", [0, 1], [1] * 8, 1),
             ("ceiling", [1, 2], [1] * 8, 2), ("alternating", [0, 2], [1] * 8, 1),
             ("alternating", [0, 2], [1, 2] + [2 if t % 2 == 0 else 1 for t in range(2, 10)], 2))
    require(len(data["deterministic"]) == len(specs), "deterministic control missing")
    for record, (rule, initial, inputs, threshold) in zip(data["deterministic"], specs, strict=True):
        left, right = initial
        rows = [[left, right, int(left >= threshold), int(right >= threshold)]]
        for step, y in enumerate(inputs):
            left = reference(left, y, rule, phase=step % 2)
            right = reference(right, y, rule, phase=step % 2)
            rows.append([left, right, int(left >= threshold), int(right >= threshold)])
        require(record == dict(rule=rule, initial=initial, inputs=inputs, threshold=threshold, records=rows),
                "deterministic control changed")
    require([item["reset"] for item in data["hysteresis"]] == ["none", "statistic-only", "full"],
            "hysteresis control missing")
    for record in data["hysteresis"]:
        rows = [[0, 8, 8, 0, 1]]
        for step in range(1, 9):
            right_mode = 0 if record["reset"] == "full" and step >= 4 else 1
            rows.append([step, 8, 8, 0, right_mode])
        require(record == dict(reset=record["reset"], lower=6, upper=10, common_input=8, records=rows),
                "full decision-state reset control failed")
    expected = [[a, b, y, b, y, round(Fraction(b + y, 2))]
                for a, b, y in product(range(4), repeat=3)]
    require(data["fir"] == dict(alphabet=list(range(4)), length=2, transitions=expected,
                                complete_window_pair_source_cases=4096), "finite-window control mismatch")
    for first, second, source in product(list(product(range(4), repeat=2)), repeat=3):
        a, b = first, second
        for y in source:
            a, b = (a[1], y), (b[1], y)
        require(a == b, "finite-window initial-state forgetting failed")
    require(data["bf16"]["precision"] == 8 and data["bf16"]["common_input"] == [129, 128],
            "BF16 control parameters changed")
    for record, initial in zip(data["bf16"]["traces"], (Fraction(1), Fraction(65, 64)), strict=True):
        actual = [initial]
        for _ in range(8):
            value = (actual[-1] + Fraction(129, 128)) / 2
            require(1 <= value < 2, "BF16 witness left the declared binade")
            actual.append(Fraction(round(value * 128), 128))
        require(record["initial"] == [initial.numerator, initial.denominator]
                and [fraction(row) for row in record["path"]] == actual
                and all(v == initial for v in actual), "independent BF16 tie check failed")
    require(data["logical_clock"] == dict(source_runs=[[1, 128], [2, 128]], bf16_native_first_max=1,
                                          fp8_native_first_max=2, common_logical_max=2,
                                          logical_coordinates=256, lhs_bytes=dict(bf16=512, fp8=256),
                                          score="only LHS array-input payload per logical row group"),
            "native/logical clock or feeder-score contract changed")


def rejected(function, value):
    try:
        function(value)
    except ValueError:
        return
    raise ValueError("corrupted evidence was accepted")


def run(folder):
    report = json.loads((folder / "report.json").read_text())
    require(report["status"] == "complete", "producer incomplete")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(report["revision"] == revision, "source revision mismatch")
    for name, digest in report["sources"].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "executed source changed")
    for name, metadata in report["files"].items():
        blob = (folder / name).read_bytes()
        require(len(blob) == metadata["bytes"] and sha256(blob).hexdigest() == metadata["sha256"],
                "retained evidence bytes changed")
    read = lambda name: json.loads((folder / name).read_text())
    kernel_data, potential_data = read("kernel.json"), read("potentials.json")
    kernel, values = audit_kernel(kernel_data), audit_potentials(potential_data)
    audit_joint(read("joint.json"), kernel, values)
    traces = read("traces.json")
    audit_traces(traces, values)
    audit_controls(read("controls.json"))
    corrupt_kernel = json.loads(json.dumps(kernel_data))
    corrupt_kernel["rows"][1][-1] += 1
    rejected(audit_kernel, corrupt_kernel)
    rejected(audit_kernel, {**kernel_data, "rows": kernel_data["rows"][:-1]})
    corrupt_potential = {**potential_data, "h": list(potential_data["h"])}
    corrupt_potential["h"][1] = [1, 1]
    rejected(audit_potentials, corrupt_potential)
    rejected(lambda data: audit_traces(data, values), traces[:-1])
    result = dict(status="passed", revision=revision, producer_imported=False, helper_imported=False,
                  potential_method="independent first-step recurrence including d=1 self-loop",
                  scalar_kernel_rows=256, joint_quadruples=65536, potential_rows=65536,
                  sharp_injection_cases=65536, probability_traces=14, trace_steps=65,
                  fir_cases=4096, expected_rejections=4,
                  general_proof_executed=False, device_implementation=False, target_energy=False)
    (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder.resolve())
