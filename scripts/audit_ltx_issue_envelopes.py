"""Measure exact issue-rate crossovers for matched low-precision LTX paths."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_ltx_joint_service import measure
from ltx_banked_lowering_schedule import (
    MODES, RESULT_BYTES, ROOT, feed, load, matrix_trace, norm_completion, service,
)
from parametric_issue_schedule import Line, completion, policy_intervals, recover


PARENT = ROOT / "reports/statistics/2026-12-17-ltx-banked-lowering-schedule"
POLICIES = ("panel-major", "tile-major", *(f"weight-major/{n}" for n in (1, 2, 4, 8)))
LOW, HIGH = Fraction(1, 2), Fraction(8)


def controls():
    checked = 0
    for constants in product(range(5), repeat=4):
        lines = tuple(Line(value, slope) for slope, value in enumerate(constants))
        oracle = lambda ticks: completion(lines, ticks)
        learned = recover(oracle, 4, LOW, HIGH)
        witnesses = {LOW, HIGH}
        for a, b in product(lines, repeat=2):
            if a.issues < b.issues and LOW < (point := a.crossing(b)) < HIGH:
                witnesses.add(point)
        for point in witnesses:
            assert oracle(point) == completion(learned, point)
            checked += 1
    curves = [
        ("direct", (Line(20, 0), Line(0, 6))),
        ("winograd", (Line(18, 0), Line(10, 4))),
    ]
    intervals, _ = policy_intervals(curves, LOW, HIGH)
    assert [a for a, _, at, _ in intervals if len(at) == 2] == [Fraction(5, 2), Fraction(5)]
    return checked


def read_parent():
    index = json.loads((PARENT / "index.json").read_bytes())
    payload = (PARENT / "evidence.zip").read_bytes()
    digest = sha256(payload).hexdigest()
    assert any(item["archive"] == "evidence.zip" and item["sha256"] == digest
               for item in index["files"])
    with ZipFile(PARENT / "evidence.zip") as archive:
        data = json.loads(gzip.decompress(archive.read("report.json.gz")))
    aligned = [row for row in data["schedules"]
               if (row["layout"], row["ports"], row["write_gap"]) == ("aligned", "split", 1)]
    reference = {(row["operator"], row["mode"], row["prep_pitch"]): row for row in aligned}
    return data["norm_quality"], reference, digest


def replay_curve(key, channels, panels, order, link, inverse, capacity, normalized, reference):
    mode, layout, ports, gap, prep = key
    plan, _ = feed(mode, channels, layout, ports == "shared", gap, prep)
    issues = panels * sum(map(len, plan))
    calls = 0

    @lru_cache(maxsize=None)
    def replay(ticks):
        nonlocal calls
        calls += 1
        scale = ticks.denominator
        row = service(key, channels, panels, order, ticks.numerator, link, inverse, capacity, scale)
        output = norm_completion(row, panels, scale) if normalized else row["last_spatial_group"]
        return Fraction(output, scale)

    lines = recover(replay, issues, LOW, HIGH)
    for probe in (Fraction(3, 4), Fraction(1), Fraction(2), Fraction(4), Fraction(7)):
        assert replay(probe) == completion(lines, probe)
    if not normalized:
        for tick in (1, 4):
            if order.startswith("weight-major/"):
                stored = reference["reuse_series"][f"{tick}/{link}/{inverse}/{capacity}"][order.split("/")[1]]
            else:
                stored = reference["credit_series"][f"{order}/{tick}/{link}/{inverse}"][str(capacity)]
            assert completion(lines, tick) == stored["last_spatial_group"]
    return lines, calls


def comparison(curves):
    intervals, at_high = policy_intervals(curves, LOW, HIGH)
    modes = sorted({name.split(":")[0] for name, _ in curves})

    def route(names):
        return sorted({name.split(":")[0] for name in names})

    critical = [a for a, _, _, _ in intervals] + [HIGH]
    costs = {mode: [min(completion(lines, point) for name, lines in curves if name.startswith(mode + ":"))
                    for point in critical] for mode in modes}
    oracle = list(map(min, zip(*costs.values(), strict=True)))
    regret = {mode: str(max(ticks - fastest for ticks, fastest in zip(totals, oracle, strict=True)))
              for mode, totals in costs.items()}
    segments = []
    for a, b, point, interior in intervals:
        at_point, between = route(point), route(interior)
        if segments and at_point == between == segments[-1][3]:
            segments[-1][1] = str(b)
        else:
            segments.append([str(a), str(b), at_point, between])
    return dict(preference=segments, high=route(at_high), regret=regret,
                menu_pieces=len(intervals))


def classify(summary):
    runs = [row[3][0] for row in summary["preference"] if len(row[3]) == 1]
    sequence = [item for index, item in enumerate(runs) if index == 0 or item != runs[index - 1]]
    return "/".join(sequence) or "tie"


def admissible(cut, region, divisor):
    if cut == "norm":
        return tuple(mode for mode in MODES
                     if region["modes"][mode]["sse"] * divisor**2 <= region["modes"][mode]["reference_energy"])
    return tuple(mode for mode in MODES
                 if region["modes"][mode]["sse"][cut] * divisor**2 <= region["reference_energy"][cut])


def inspect(data, quality, normalized_rows, reference):
    operators = defaultdict(list)
    for row in data:
        operators[row["channels"], -(-row["outputs"] // 128)].append(row["operator"])
    archives = dict(spatial=defaultdict(list), norm=defaultdict(list))
    for kind, collection in ((archives["spatial"], quality), (archives["norm"], normalized_rows)):
        for row in collection:
            kind[row["operator"]].append(row)

    profiles = []
    count = Counter()
    for (channels, panels), ids in operators.items():
        modes = (("spatial", 2**14), ("spatial", 2**16), ("spatial", RESULT_BYTES))
        if any(archives["norm"].get(op) for op in ids):
            modes += (("norm", RESULT_BYTES - 32 * panels * 512),)
        for (cut, capacity), pitch, link, inverse in product(modes, (1, 4), (1, 4), ("local", "external")):
            curves = []
            prices = (1, pitch)
            for mode, prep in zip(MODES, prices, strict=True):
                key = (mode, "aligned", "split", 1, prep)
                record = 2048 if mode == MODES[0] else 10240
                for order in POLICIES:
                    if order.startswith("weight-major/") and int(order.split("/")[1]) * record > capacity:
                        continue
                    saved = reference[ids[0], mode, prep]
                    lines, queries = replay_curve(key, channels, panels, order, link, inverse,
                                                  capacity, cut == "norm", saved)
                    curves.append((f"{mode}:{order}", lines))
                    count["queries"] += queries
                    count["curves"] += 1
                    count["nonlinear"] += len(lines) > 1
            timing = comparison(curves)
            rule = classify(timing)
            count[f"{cut}/{rule}"] += 1
            profiles.append(dict(channels=channels, panels=panels, operators=ids, cut=cut, capacity=capacity,
                                 pitch=pitch, link=link, inverse=inverse,
                                 curves={key: [asdict(line) for line in lines] for key, lines in curves},
                                 timing=timing, rule=rule))
            for divisor in (64, 128):
                for region in (item for op in ids for item in archives[cut].get(op, ())):
                    options = admissible(cut if cut == "norm" else "local", region, divisor)
                    result = rule if len(options) == 2 else "+".join(options) or "none"
                    count[f"admissibility/{cut}/{divisor}/{len(options)}/{result}"] += 1
        print(f"Finished {channels=} {panels=} with {count['curves']} cumulative curves", flush=True)
        matrix_trace.cache_clear()
        service.cache_clear()
    return dict(profiles=profiles, counts=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    normalized, reference, digest = read_parent()
    ledger, quality, quality_hash = load()
    report = inspect(ledger["operators"], quality, normalized, reference)
    report.update(controls=checks, joint=measure(), source=digest, spatial_source=quality_hash,
                  minimum=str(LOW), maximum=str(HIGH))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False, sort_keys=True).encode(), mtime=0)
    )
    print(f"{checks} envelope controls, {len(report['profiles'])} modeled profiles", flush=True)


if __name__ == "__main__":
    main()
