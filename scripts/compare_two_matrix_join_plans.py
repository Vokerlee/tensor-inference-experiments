"""Check static precision and residency decisions at a signed GEMM join."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import json

from compare_last_read_static import Job, optimum


TOLERANCE = 256  # 2 in units of 1/128.
BASE = 256 * 128
MODES = tuple(product(("bf16", "fp8"), repeat=2))


@dataclass(frozen=True)
class Case:
    name: str
    direction: int
    bias: int
    count_bounds: tuple


CASES = (
    Case("calibration-add", 1, 2 * BASE + 3, ((252, 256), (252, 256))),
    Case("calibration-difference", -1, -256, ((252, 256), (252, 256))),
    Case("held-add", 1, 2 * BASE + 162, ((224, 256), (220, 256))),
    Case("held-difference", -1, -256, ((224, 256), (0, 256))),
    Case("held-saturation", 1, 2 * BASE + 384, ((160, 256), (199, 256))),
    Case("boundary-intervention", 1, 2 * BASE + 222, ((224, 256), (220, 256))),
)


def affine(case, modes):
    constant = BASE * (1 + case.direction) - case.bias
    return constant, int(modes[0] == "bf16"), case.direction * int(modes[1] == "bf16")


def value(form, a, b):
    return form[0] + form[1] * a + form[2] * b


def error(reference, candidate, a, b):
    return abs(max(0, value(reference, a, b)) - max(0, value(candidate, a, b)))


def bound(case, modes):
    reference, candidate = affine(case, ("bf16", "bf16")), affine(case, modes)
    sides_a, sides_b = case.count_bounds
    points = set(product(sides_a, sides_b))
    for const, da, db in (reference, candidate):
        if da:
            points.update((Fraction(-const - db * b, da), b) for b in sides_b)
        if db:
            points.update((a, Fraction(-const - da * a, db)) for a in sides_a)
    # Both preactivations are affine. Any crossing of their two zero
    # lines has zero error. The remaining piecewise-linear extrema lie
    # at corners or at a zero-line crossing of a rectangle edge.
    return max(error(reference, candidate, a, b) for a, b in points
               if sides_a[0] <= a <= sides_a[1] and sides_b[0] <= b <= sides_b[1])


def exact(case, modes):
    ref, cand = affine(case, ("bf16", "bf16")), affine(case, modes)
    return {
        (a, b): error(ref, cand, a, b)
        for a, b in product(*(range(low, high + 1) for low, high in case.count_bounds))
    }


def schedule(modes, *, separate_ports, alias):
    schedules = []
    orders = (("a", "b"), ("b", "a")) if alias else ((None, None),)
    for first, second in orders:
        jobs, edges = [], {}
        for branch, mode in zip(("a", "b"), modes, strict=True):
            read, matrix = "read-" + branch, "matrix-" + branch
            load = 2 if mode == "bf16" else 1
            issues = load + int(branch == second)
            jobs.extend((Job(read, "port-" + branch if separate_ports else "port", load),
                         Job(matrix, "matrix", issues)))
            edges[matrix] = [(read, load)]
            if branch == second:
                first_issues = 2 if modes[("a", "b").index(first)] == "bf16" else 1
                edges[matrix].append(("matrix-" + first, first_issues))
        jobs.append(Job("join", "vector", 1))
        edges["join"] = [(job.name, job.duration) for job in jobs if job.unit == "matrix"]
        schedules.append(optimum(jobs, edges))
    return min(schedules, key=lambda row: row["finish"])


def select(timing, safe, cap):
    options = [
        (row["finish"], slots, modes)
        for (modes, slots), row in timing.items()
        if slots <= cap and modes in safe
    ]
    return min(options)


def main():
    timings = {ports: {
        (modes, slots): schedule(modes, separate_ports=ports, alias=(slots == 1))
        for modes, slots in product(MODES, (1, 2))
    } for ports in (False, True)}
    results = []
    for case in CASES:
        errors = {modes: exact(case, modes) for modes in MODES}
        joint = {modes for modes in MODES if bound(case, modes) <= TOLERANCE}
        independent = {modes for modes in MODES if sum(
            high for (_, high), mode in zip(case.count_bounds, modes, strict=True) if mode == "fp8"
        ) <= TOLERANCE}
        exhaustive = {modes for modes in MODES if max(errors[modes].values()) <= TOLERANCE}
        assert joint == exhaustive
        assert independent <= joint
        decisions = []
        for ports, cap in product((False, True), (1, 2)):
            picked = select(timings[ports], joint, cap)
            simple = select(timings[ports], independent, cap)
            counts = next(iter(errors.values())).keys()
            oracle_total = sum(select(timings[ports], {
                modes for modes in MODES if errors[modes][point] <= TOLERANCE
            }, cap)[0] for point in counts)
            assert picked[0] <= simple[0] and oracle_total <= picked[0] * len(counts)
            decisions.append(dict(separate_ports=ports, cap_slots=cap, joint=picked,
                                  independent=simple, oracle_sum=oracle_total, rows=len(counts)))
        results.append(dict(case=case.name, maximum_error={
            "+".join(modes): str(max(errors[modes].values()) / 128)
            for modes in MODES
        }, joint=sorted(joint), independent=sorted(independent), decisions=decisions))
    assert ("fp8", "fp8") not in results[0]["joint"]
    assert all(("fp8", "fp8") in results[i]["joint"] for i in (1, 3, 4))
    assert ("fp8", "fp8") not in results[2]["joint"]
    boundary = results[-1]["decisions"][0]
    assert boundary["oracle_sum"] < boundary["joint"][0] * boundary["rows"]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
