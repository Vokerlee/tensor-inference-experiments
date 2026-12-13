"""Frozen exact probability checks for controller resource potentials."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from audit_continuation_summary import round_significand
from controller_rounding import (
    RULES, coupling_potential, half_update, hysteretic_mode, input_potential,
)

ROOT = Path(__file__).resolve().parents[1]
MAXIMUM = 65535
GAPS = (0, 1, 2, 3, 7, 8, 15, 16, 31, 255, 256, 1023, 32767, 65535)
FILES = ("scripts/controller_rounding.py", "scripts/probe_controller_potential.py",
         "scripts/audit_controller_potential.py", "scripts/audit_continuation_summary.py",
         "scripts/research_log_capsule.py", "tests/test_controller_rounding.py",
         ".github/workflows/controller-potential.yml")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(value):
    return [value.numerator, value.denominator]


def kernels():
    rows = []
    for state, observation in product(range(16), repeat=2):
        deterministic = [half_update(state, observation, rule) for rule in RULES[:3]]
        alternating = [half_update(state, observation, "alternating", step=t) for t in (0, 1)]
        stochastic = [half_update(state, observation, "stochastic", coin=c) for c in (0, 1)]
        rows.append([state, observation, *deterministic, *alternating, *stochastic])
    return dict(columns=["state", "input", "nearest-even", "floor", "ceiling",
                         "alternating0", "alternating1", "coin0", "coin1"], rows=rows)


def joint_drift(potentials):
    histogram = Counter()
    digest = sha256()
    for x, other, y, other_y in product(range(16), repeat=4):
        distance, event = abs(x - other), abs(y - other_y)
        next_gaps = [abs(half_update(x, y, "stochastic", coin=c)
                         - half_update(other, other_y, "stochastic", coin=c)) for c in (0, 1)]
        bound = potentials[distance] - int(distance > 0) + input_potential(event)
        actual = sum(potentials[d] for d in next_gaps) / 2
        slack = bound - actual
        require(slack >= 0, f"drift failed at {(x, other, y, other_y)}")
        row = [x, other, y, other_y, distance, event, *next_gaps, *ratio(slack)]
        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
        histogram[str(slack)] += 1
    return dict(quadruples=16**4, joint_row_sha256=digest.hexdigest(),
                drift_slack_histogram=dict(sorted(histogram.items(), key=lambda item: Fraction(item[0]))))


def gap_traces(potentials):
    traces = []
    for initial in GAPS:
        law = {initial: Fraction(1)}
        occupation = Fraction(0)
        records = []
        for step in range(65):
            denominator = 1 << step
            lower, remainder = divmod(initial, denominator)
            expected = {lower: Fraction(denominator - remainder, denominator)}
            if remainder:
                expected[lower + 1] = Fraction(remainder, denominator)
            require(law == expected, "two-point propagation law failed")
            survival = 1 - law.get(0, Fraction(0))
            remaining = sum(probability * potentials[d] for d, probability in law.items())
            require(occupation + remaining == potentials[initial], "occupation identity failed")
            records.append(dict(step=step,
                                law=[[d, *ratio(probability)] for d, probability in sorted(law.items())],
                                survival=ratio(survival), occupation_before=ratio(occupation),
                                remaining=ratio(remaining)))
            occupation += survival
            successor = defaultdict(Fraction)
            for d, probability in law.items():
                successor[d // 2] += probability / 2
                successor[(d + 1) // 2] += probability / 2
            law = dict(successor)
        traces.append(dict(initial_gap=initial, records=records))
    return traces


def deterministic_trace(rule, start, inputs, threshold):
    left, right = start
    records = [[left, right, int(left >= threshold), int(right >= threshold)]]
    for step, value in enumerate(inputs):
        left = half_update(left, value, rule, step=step)
        right = half_update(right, value, rule, step=step)
        records.append([left, right, int(left >= threshold), int(right >= threshold)])
    return dict(rule=rule, initial=list(start), inputs=inputs, threshold=threshold, records=records)


def controls():
    traces = [deterministic_trace(rule, initial, [1] * 8, threshold) for rule, initial, threshold in
              (("nearest-even", (0, 2), 1), ("floor", (0, 1), 1), ("ceiling", (1, 2), 2),
               ("alternating", (0, 2), 1))]
    variable = [1, 2] + [2 if t % 2 == 0 else 1 for t in range(2, 10)]
    traces.append(deterministic_trace("alternating", (0, 2), variable, 2))
    for item in traces[:3] + traces[4:]:
        require(all(row[0] != row[1] for row in item["records"]), "persistent control coalesced")
    require(traces[3]["records"][2][0] == traces[3]["records"][2][1], "constant alternating control failed")
    hysteresis = []
    for reset in ("none", "statistic-only", "full"):
        left_mode, right_mode = 0, 1
        rows = [[0, 8, 8, left_mode, right_mode]]
        for step in range(8):
            left_mode = hysteretic_mode(8, left_mode, 6, 10)
            right_mode = hysteretic_mode(8, right_mode, 6, 10)
            if (step + 1) % 4 == 0 and reset == "full":
                left_mode = right_mode = 0
            rows.append([step + 1, 8, 8, left_mode, right_mode])
        require(all(row[3] != row[4] for row in rows) if reset != "full"
                else rows[4][3] == rows[4][4], "hysteresis reset control failed")
        hysteresis.append(dict(reset=reset, lower=6, upper=10, common_input=8, records=rows))
    windows = list(product(range(4), repeat=2))
    fir_kernel = []
    for window in windows:
        for value in range(4):
            successor = (window[1], value)
            statistic = half_update(*successor, "nearest-even")
            fir_kernel.append([*window, value, *successor, statistic])
    fir_cases = 0
    for first, second, source in product(windows, windows, windows):
        a, b = first, second
        for value in source:
            a, b = (a[1], value), (b[1], value)
        require(a == b == source, "two-sample finite window failed to forget")
        fir_cases += 1
    native = []
    observation = Fraction(129, 128)
    for initial in (Fraction(1), Fraction(65, 64)):
        values = [initial]
        for _ in range(8):
            values.append(round_significand((values[-1] + observation) / 2, 8))
        require(all(value == initial for value in values), "normal BF16 deadband failed")
        native.append(dict(initial=ratio(initial), path=[ratio(value) for value in values]))
    source = [1] * 128 + [2] * 128
    clock = dict(source_runs=[[1, 128], [2, 128]], bf16_native_first_max=max(source[:128]),
                 fp8_native_first_max=max(source[:256]), common_logical_max=max(source),
                 logical_coordinates=256, lhs_bytes=dict(bf16=512, fp8=256),
                 score="only LHS array-input payload per logical row group")
    require(clock["bf16_native_first_max"] != clock["fp8_native_first_max"], "clock negative missing")
    return dict(deterministic=traces, hysteresis=hysteresis,
                fir=dict(alphabet=list(range(4)), length=2, transitions=fir_kernel,
                         complete_window_pair_source_cases=fir_cases),
                bf16=dict(precision=8, common_input=ratio(observation), traces=native), logical_clock=clock)


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    command = ["git", "-c", "index.threads=1", "-c", "core.preloadIndex=false", "status", "--porcelain"]
    require(not subprocess.check_output(command, cwd=ROOT), "commit source before collecting evidence")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", python=platform.python_version(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   text=True).strip(),
                  sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  contract=dict(grid="fixed nonnegative integers", fresh_coin="one fair bit per update",
                                coupled_coin="same bit in paired updates", decision="pre-update state",
                                logical_group="256 source coordinates in both BF16 and FP8",
                                scores="common stateless threshold and bounded common mode-price gap"),
                  claims=dict(general_proof_executed=False, novelty=False, neural_quality=False,
                              target_energy=False, target_cycles=False, device_implementation=False))
    try:
        potentials = [coupling_potential(d) for d in range(MAXIMUM + 1)]
        for event in range(MAXIMUM + 1):
            actual = (potentials[event // 2] + potentials[(event + 1) // 2]) / 2
            require(actual == input_potential(event), "sharp injection identity failed")
        pieces = {"kernel.json": kernels(),
                  "potentials.json": dict(maximum=MAXIMUM, h=[ratio(value) for value in potentials]),
                  "joint.json": joint_drift(potentials), "traces.json": gap_traces(potentials),
                  "controls.json": controls()}
        for name, value in pieces.items():
            (output / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")
        report.update(status="complete", scalar_kernel_rows=256, joint_quadruples=16**4,
                      potential_rows=MAXIMUM + 1, sharp_injection_cases=MAXIMUM + 1,
                      probability_traces=len(GAPS), trace_steps=65,
                      fir_cases=pieces["controls.json"]["fir"]["complete_window_pair_source_cases"],
                      maximum_initial_potential=ratio(potentials[-1]),
                      maximum_input_potential=ratio(input_potential(MAXIMUM)))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(output.glob("*.json")) if p.name != "report.json"}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
