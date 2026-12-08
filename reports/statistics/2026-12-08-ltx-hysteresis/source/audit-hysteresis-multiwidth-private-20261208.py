"""Recount deadband curves and price an optimistic ordinary-width control."""

from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from width_budget_reference_private_20261208 import allocate, hull


def scalar(values, cap):
    last = None
    result, updates, sse = [], 0, 0.
    for value in values:
        code = round(value)
        chosen = last if code and last is not None and abs(value - last) <= cap else code
        if chosen:
            updates += chosen != last
            last = chosen
        result.append(chosen)
        sse += (value - chosen) ** 2
    return result, updates, sse


def main():
    root = Path.cwd()
    ops = Path(__file__).resolve().parent
    output = root / "results/ltx-hysteresis-multiwidth-audit-private-20261208"
    output.mkdir(exist_ok=False)
    names = ("ltx-hysteresis-private-20261208", "ltx-hysteresis-static-controls-private-20261208")
    paths = [root / "results" / name / "report.json" for name in names]
    reports = [json.loads(path.read_text()) for path in paths]
    assert all(report["status"] == "complete" and not report["experiments"]["dirty"] for report in reports)
    prototype = runpy.run_path(str(ops / "ltx-hysteresis-private-20261208.py"))
    alphabet = (-1.5, -.75, -.625, -.5, 0., .5, .625, .75, 1.5)
    sequences = list(product(alphabet, repeat=4))
    normalized = np.array(sequences, np.float64).T
    codes = np.rint(normalized).astype(np.int16)
    for cap in prototype["CAPS"]:
        actual = prototype["episode"](normalized, codes, np.zeros(4, np.int32), cap)
        expected = [scalar(sequence, cap) for sequence in sequences]
        assert actual["candidate_multiplier_updates"] == sum(row[1] for row in expected)
        assert actual["candidate_source_sse"] == sum(row[2] for row in expected)
        assert actual["changed_values"] == int(np.count_nonzero(np.array([row[0] for row in expected]).T != codes))
    recounted = 0
    for report in reports:
        for key, counts in report["totals"].items():
            total = Counter()
            for operator in report["operators"]:
                local = Counter()
                for family in operator["policies"][key]["families"]:
                    local.update({name: value for name, value in family.items()
                                  if name not in ("cfg_branch", "k_start", "token_start")})
                    assert family["token_start"] % 16 == 0 and family["k_start"] % 256 == 0
                    recounted += 1
                assert dict(local) == operator["policies"][key]["totals"]
                total.update(local)
            assert dict(total) == counts
    tie_path = root / "reports/statistics/2026-12-08-ltx-tie-holds/results/ltx-tie-hold-lastvalid-private-20261208/report.json.gz"
    ties = json.loads(gzip.decompress(tie_path.read_bytes()))
    for width in (4, 6, 8):
        actual = reports[0]["totals"][f"{width}/0.5"]
        expected = ties["totals"][str(width)]
        for field in ("values", "source_rows", "episodes", "nonzero_values", "zeros", "changed_values",
                      "baseline_multiplier_updates", "candidate_multiplier_updates", "incremental_multiplier_updates_avoided"):
            assert actual[field] == expected[field]
        assert actual["baseline_source_sse"] == actual["candidate_source_sse"]
    # Width7/8 choices use current source ranges, the same fixed INT8 weights,
    # and identical cohort resets. Relaxing cohort indivisibility is OFFLINE.
    benefits = []
    for wide, narrow in zip(reports[0]["operators"], reports[1]["operators"], strict=True):
        assert wide["arrays_sha256"] == narrow["arrays_sha256"]
        for a, b in zip(wide["policies"]["8/0.5"]["families"], narrow["policies"]["7/0.5"]["families"], strict=True):
            assert [a[name] for name in ("cfg_branch", "k_start", "token_start")] == [b[name] for name in ("cfg_branch", "k_start", "token_start")]
            cost = b["baseline_source_sse"] - a["baseline_source_sse"]
            gain = a["baseline_multiplier_updates"] - b["baseline_multiplier_updates"]
            assert cost >= 0
            if gain > 0:
                benefits.append((cost / gain, cost, gain))
    benefits.sort()
    comparisons = []
    baseline = reports[0]["totals"]["8/0.5"]
    for cap in prototype["CAPS"]:
        current = reports[0]["totals"][f"8/{cap}"]
        budget = current["candidate_source_sse"] - baseline["baseline_source_sse"]
        remaining, whole_gain, fractional_gain, selected = budget, 0, 0., 0
        for _, cost, gain in benefits:
            if cost <= remaining:
                remaining -= cost
                whole_gain += gain
                selected += 1
            else:
                fractional_gain = gain * remaining / cost
                break
        comparisons.append(dict(cap=cap, additional_source_sse_budget=budget,
                                live_hold_updates_avoided=current["incremental_multiplier_updates_avoided"],
                                offline_whole_cohort_width78_updates_avoided=whole_gain,
                                offline_fractional_width78_upper_updates_avoided=whole_gain + fractional_gain,
                                whole_cohorts_selected=selected,
                                caveat="Retrospective source-error allocation; fractional last cohort is not executable. No live width-selection or energy claim."))
    fixed = []
    for width in range(2, 9):
        parent = reports[0] if width in (4, 6, 8) else reports[1]
        counts = parent["totals"][f"{width}/0.5"]
        fixed.append(dict(width=width, source_sse=counts["baseline_source_sse"], multiplier_input_changes=counts["baseline_multiplier_updates"], zeros=counts["zeros"]))
    # All2..8-bit choices, one per cohort, with an offline fractional relaxation.
    cohorts = []
    for index in range(len(reports[0]["operators"])):
        choices = {}
        for width in range(2, 9):
            parent = reports[0] if width in (4, 6, 8) else reports[1]
            choices[width] = parent["operators"][index]["policies"][f"{width}/0.5"]["families"]
        for ordinal, reference in enumerate(choices[8]):
            points = []
            for width in range(2, 9):
                current = choices[width][ordinal]
                assert [current[name] for name in ("cfg_branch", "k_start", "token_start")] == [reference[name] for name in ("cfg_branch", "k_start", "token_start")]
                points.append((current["baseline_source_sse"] - reference["baseline_source_sse"],
                               reference["baseline_multiplier_updates"] - current["baseline_multiplier_updates"]))
            cohorts.append(points)
    assert len(cohorts) == 7680
    multiwidth = []
    for case in comparisons:
        multiwidth.append(dict(cap=case["cap"],
                               **allocate(cohorts, case["additional_source_sse_budget"]),
                               live_hold_updates_avoided=case["live_hold_updates_avoided"]))
    # Independent exhaustive complete-plan mixing for small constructed cases.
    oracle_checks = 0
    for a in range(1, 5):
        toy = [[(0., 0), (1., a), (3., a + 1)], [(0., 0), (.5, 1), (2., 4)], [(0., 0), (1., 2), (4., 3)]]
        plans = [(sum(row[0] for row in option), sum(row[1] for row in option)) for option in product(*toy)]
        for budget in (0., .1, .5, 1., 1.5, 2.5, 4., 6.):
            best = max(gain for cost, gain in plans if cost <= budget)
            for c1, g1 in plans:
                for c2, g2 in plans:
                    if c1 <= budget <= c2 and c1 < c2:
                        best = max(best, g1 + (g2 - g1) * (budget - c1) / (c2 - c1))
            actual = allocate(toy, budget)
            assert abs(actual["fractional_upper_updates_avoided"] - best) < 1e-10
            assert actual["whole_choice_source_sse_used"] <= budget
            oracle_checks += 1
    resources = []
    for job in ("ltx-hysteresis-clean-private-20261208", "ltx-hysteresis-static-controls-private-20261208"):
        state = json.loads((ops / (job + "-state.json")).read_text())
        assert state["status"] == "complete" and state["exit_code"] == 0
        profile = [json.loads(line) for line in (ops / (job + ".log")).read_text().splitlines() if line.startswith('{"phase":')][-1]
        events = {key: int(value) for key, value in (line.split() for line in profile["events"].splitlines())}
        assert not any(events.values())
        resources.append(dict(job=job, peak_bytes=int(profile["memory_peak"]), events=events))
    report = dict(status="complete", **source_provenance(root, ["array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), checks=dict(scalar_sequence_cap_checks=len(sequences)*5,
                      complete_family_recounts=recounted, matched_nearest_tie_widths=3, width78_cohorts=7680),
                  parents=[dict(path=str(path.relative_to(root)), sha256=digest(path)) for path in paths],
                  fixed_widths=fixed, width78_comparisons=comparisons, multiwidth_comparisons=multiwidth, multiwidth_constructed_oracle_checks=oracle_checks, helper_sha256=digest(ops / "width_budget_reference_private_20261208.py"), resources=resources)
    save_report(output / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
