"""Audit placements committed before the backward release order is known."""

import argparse
import gzip
from itertools import groupby
import json
from pathlib import Path


ARCHIVE = Path("reports/statistics/2026-12-20-convnext-overlapping-retention")


def identity(candidate):
    # The complete placement and scheduling policy must agree before release.
    return json.dumps([candidate["placement"], candidate["policy"]], sort_keys=True)


def within(candidate, reference):
    assert candidate["metrics"].keys() == reference["metrics"].keys()
    return all(candidate["metrics"][key] <= limit
               for key, limit in reference["metrics"].items())


def select(plans, references):
    feasible = [
        rows for rows in plans
        if all(within(row, target) for row, target in zip(rows, references, strict=True))
    ]
    if not feasible:
        return None
    rows = min(feasible, key=lambda group: (
        max(row["finish"] for row in group),
        sum(row["finish"] for row in group),
        identity(group[0]),
    ))
    return {
        "modes": rows[0]["modes"],
        "caps": rows[0]["caps"],
        "policy": rows[0]["policy"],
        "finishes": [row["finish"] for row in rows],
        "trace_digests": [row["digest"] for row in rows],
    }


def audit(archive):
    profiles = sorted(archive["profiles"], key=lambda row: row["rate"])
    comparisons = []
    for rate, group in groupby(profiles, key=lambda row: row["rate"]):
        cases = sorted(group, key=lambda row: (row["order"], row["stagger"]))
        assert {(case["order"], case["stagger"]) for case in cases} == {
            ("fifo", 0), ("fifo", 512), ("lifo", 0), ("lifo", 512)
        } and len(cases) == 4
        menus = [{identity(row): row for row in case["candidates"]} for case in cases]
        assert all(len(menu) == len(case["candidates"]) for menu, case in zip(menus, cases, strict=True))
        common = set.intersection(*(set(menu) for menu in menus))
        plans = [tuple(menu[key] for menu in menus) for key in sorted(common)]
        backing = [rows for rows in plans if "result" not in rows[0]["modes"]]
        references = [case["incumbent"] for case in cases]
        comparisons.append({
            "result_rate": rate,
            "move_rate": cases[0]["move"],
            "cases": [[case["order"], case["stagger"]] for case in cases],
            "common_plans": len(common),
            "backing_known_order": [row["finish"] for row in references],
            "best_known_order": [case["best"]["finish"] for case in cases],
            "committed_backing": select(backing, references),
            "committed_any": select(plans, references),
        })
    return {"offsets": archive["offsets"], "dma_rate": archive["backing_rate"], "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for path in sorted(ARCHIVE.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as source:
            results.append(audit(json.load(source)))
    assert {(tuple(result["offsets"]), result["dma_rate"]) for result in results} == {
        ((0, 3), 4), ((0, 3), 16), ((3, 0), 4), ((3, 0), 16)
    }
    args.output.write_text(json.dumps(results, indent=2) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
