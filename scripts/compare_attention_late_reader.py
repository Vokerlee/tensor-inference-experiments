"""Add a mandatory exact probability reader to the frozen PV schedule menu."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from compare_attention_joint_decision import SourceLayout, counts_at, solve
from compare_attention_prefetch_lead import select_cases
from compare_attention_protected_path import ROOT, TIMING


PREVIOUS = ROOT / "reports/statistics/2026-12-19-attention-prefetch-lead/result.json"
LOCAL = 4096
EXTRA = 64
INGRESS = 128
SPLIT_INGRESS = 64
PROFILES = (
    ("single_reader", 97, LOCAL, SourceLayout()),
    ("keep_row_zero", 97, LOCAL, SourceLayout(pinned=(True, False))),
    ("keep_row_one", 97, LOCAL, SourceLayout(pinned=(False, True))),
    ("late_exact_default", 97, LOCAL, SourceLayout(pinned=(True, True))),
    ("late_exact_unified", 97, LOCAL + EXTRA, SourceLayout(pinned=(True, True))),
    ("late_exact_split_fast", 97, LOCAL, SourceLayout(pinned=(True, True), tail_lanes=16, tail_rate=32)),
    ("late_exact_split_slow", 97, LOCAL, SourceLayout(pinned=(True, True), tail_lanes=16, tail_rate=4)),
    ("late_exact_split_cold", None, LOCAL, SourceLayout(pinned=(True, True), tail_lanes=16, tail_rate=32)),
)


def compare(fast, wide, ticks, cap, lead, source, *, free=False):
    panels = {None}
    if lead is not None:
        panels.update(path[0] for path in (*fast, *wide))

    def priced(panel, deadline=None):
        occupied = max(0, TIMING["panel_ticks"] - lead) if panel is not None else 0
        return solve(fast, wide, ticks, cap, ingress=INGRESS, resident=panel, prepared=occupied,
                     fallback_deadline=deadline, source=source, observation_ready=0 if free else None)

    fixed = [(panel, priced(panel)) for panel in sorted(panels, key=repr)]
    fallback = min((r["fallback"][0] for _, r in fixed if r["fallback"] is not None), default=None)
    candidate = min((r["candidate"][0] for _, r in fixed if r["candidate"] is not None), default=None)
    witnesses = []
    if fallback is not None:
        for panel, outcome in fixed:
            if outcome["fallback"] is None or outcome["candidate"] is None:
                continue
            revised = outcome if outcome["fallback"][0] == fallback else priced(panel, fallback)
            if revised["protected"] is not None:
                witnesses.append(dict(resident=panel, protected=revised["protected"]))
    best = min(witnesses, key=lambda x: (x["protected"][0][0], x["protected"][0][1]), default=None)
    return dict(fixed_wide=fallback, fixed_narrow_if_certified=candidate, joint=best, candidates=fixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PREVIOUS.read_bytes()
    archived = {entry["case"]: entry for entry in json.loads(prior)}
    cases = []
    for case, fast, wide, ticks in select_cases():
        limit = fast[0][-1][1]
        rows = []
        for name, lead, cap, layout in PROFILES:
            sink_traffic = []
            for t in range(1, (4 * limit + INGRESS - 1) // INGRESS + 1):
                old = counts_at(t - 1, limit, INGRESS)
                new = counts_at(t, limit, INGRESS)
                sink_traffic.append(2 * sum(max(0, b - max(a, limit - layout.tail_lanes))
                                            for a, b in zip(old, new, strict=True)))
            assert max(sink_traffic) <= SPLIT_INGRESS
            response = compare(fast, wide, ticks, cap, lead, layout)
            free = compare(fast, wide, ticks, cap, lead, layout, free=True)
            if name == "single_reader":
                control = next(row for row in archived[case]["rows"] if row["lead"] == lead)
                assert [response["fixed_wide"], response["fixed_narrow_if_certified"]] == [
                    control["fixed"], control["known"]]
                if control["joint"]:
                    assert json.dumps(response["joint"]["protected"]) == json.dumps(
                        control["joint"]["result"]["protected"])
                else:
                    assert response["joint"] is None
            if name == "late_exact_default":
                assert response["fixed_wide"] is None and response["fixed_narrow_if_certified"] is None
                assert free["fixed_wide"] is None
            row = dict(name=name, lead=lead, cap=cap, reserved_tail_bytes=4 * layout.tail_lanes,
                       extra_reader_ticks=layout.exact_read_ticks(limit), maximum_tail_ingress=max(sink_traffic),
                       paid=response, free_observer=free)
            rows.append(row)
            joint = response["joint"]
            print(case, name, response["fixed_wide"], response["fixed_narrow_if_certified"],
                  None if joint is None else [path[0] for path in joint["protected"][:2]])
        cases.append(dict(case=case, keys_per_row=limit, cases=rows))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(status="complete", source_sha256=sha256(prior).hexdigest(),
                                          cases=cases), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
