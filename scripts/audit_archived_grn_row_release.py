"""Verify row release timing and compare every certified periodic pattern."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from archived_grn_observer_service import PROTOCOL as TIMED, joined_cases
from archived_grn_periodic_service import PROTOCOL as PERIODIC
from archived_grn_row_release import ARCHIVE, PROTOCOL, load_cohorts
from audit_archived_grn_observer_service import selected
from audit_archived_grn_periodic_service import check_rate


def widths(timed):
    result = defaultdict(list)
    for block, _, tolerance, cap, budget, rows, trace in joined_cases(timed):
        later = {index: score for index, _, _, score in trace}
        guided = selected([later.get(i, row["0"]) for i, row in enumerate(rows)], budget)
        eager = selected([row[str(cap)] for row in rows], budget)
        result[block, tolerance, cap].append({"wide": (2,) * len(rows), "guided": guided, "eager": eager})
    return result


def finite(offers, choices, raw, link, capacity, issue, checkpoints):
    writer = observer = matrix = receiver = 0
    releases, drained, live = [], [], []
    peak = 0
    for index in range(max(checkpoints)):
        phase = index % len(offers)
        ingress, observe, amount, group_return = offers[phase]
        widths = choices[phase]
        assert group_return == len(widths) * link and amount == issue * (len(widths) + sum(widths))
        credit_ready = releases[index - raw] if index >= raw else 0
        writer = max(writer, credit_ready) + ingress
        observer = max(observer, writer) + observe
        matrix = max(matrix, observer)
        for selected_width in widths:
            live = [end for end in live if end > matrix]
            assert len(live) < capacity
            matrix += issue * (1 + selected_width)
            receiver = max(receiver, matrix) + link
            live.append(receiver)
            peak = max(peak, len(live))
        releases.append(matrix)
        if index + 1 in checkpoints:
            drained.append(receiver)
    assert peak <= 2
    return drained, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    model = json.loads(TIMED.read_bytes())
    row_widths = widths(model)
    checkpoints = json.loads(PERIODIC.read_bytes())["drained_cohorts"]
    output = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert output["protocol_sha256"] == sha256(raw).hexdigest()
    assert output["prior_sha256"] == sha256(ARCHIVE.read_bytes()).hexdigest()
    totals = Counter()
    cases = load_cohorts()
    peak, checked = 0, 0
    for previous, current in zip(cases, output["cases"], strict=True):
        settings = current["settings"]
        assert previous["settings"] == settings
        link, raw_slots, result_slots = settings[-3:]
        issue = model["issue_ticks"]
        shapes = row_widths[tuple(settings[:3])]
        assert link <= issue * protocol["min_row_issues"]
        nodes = []
        for group, row in zip(previous["choices"], current["choices"], strict=True):
            assert group["modes"] == row["modes"]
            modes = row["modes"]
            offers = [case[mode] for case, mode in zip(previous["offers"], modes, strict=True)]
            actual_rows = [shape[mode] for shape, mode in zip(shapes, modes, strict=True)]
            surrogate = [(*offer[:3], link) for offer in offers]
            check_rate(row, surrogate, raw_slots, None)
            assert Fraction(*row["drift"]) <= Fraction(*group["drift"])
            expected, occupied = finite(offers, actual_rows, raw_slots, link,
                                        result_slots * protocol["rows_per_cohort"], issue, checkpoints)
            assert row["drained"] == expected
            peak = max(peak, occupied)
            assert all(a <= b for a, b in zip(row["drained"], group["drained"], strict=True))
            nodes.append((Fraction(*row["drift"]), row["drained"][1]))
            checked += 1
        best = min(range(len(nodes) - 1), key=lambda i: (*nodes[i], i))
        short = min(range(len(nodes) - 1), key=lambda i: (nodes[i][1], nodes[i][0], i))
        assert current["steady"] == best and current["short"] == short
        prior_best = previous["choices"][previous["steady"]]
        prior_wide = previous["choices"][0]
        prior_wins = Fraction(*prior_best["drift"]) < Fraction(*prior_wide["drift"])
        now_wins = nodes[best][0] < nodes[0][0]
        totals["row_best_beats_wide"] += now_wins
        totals["lost_adaptive_advantage"] += prior_wins and not now_wins
        totals["gained_adaptive_advantage"] += now_wins and not prior_wins
        totals["wide_faster_by_row"] += nodes[0][0] < Fraction(*prior_wide["drift"])
        totals["best_mode_changes"] += current["choices"][best]["modes"] != prior_best["modes"]
        totals["row_guided_beats_wide"] += nodes[-2][0] < nodes[0][0]
    assert output["totals"] == totals
    final = {"counts": {"service_cases": len(cases), "rate_certificates": checked, "peak_live_rows": peak}, "totals": totals}
    (target / "audit.json").write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
    print(json.dumps(final, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
