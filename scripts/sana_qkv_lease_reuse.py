"""Price cross-group QKV argument retention, including its RHS budget cost."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, RHS_BLOCK
from sana_native_receiver import phased_tail
from sana_ordered_consumer import ConsumerCalendar, INPUT, REPORTS, TIMED
from sana_retained_qkv import PARENT, TILE, build_calendar
from residual_layer_placement import BANK_WORD


PRIOR = REPORTS / "2026-12-20-sana-retained-qkv/result.json"
RESERVED = dict(rhs_chunk=RHS_BLOCK, lhs_first=True, progressive=True, protect_first=True)
MODES = {
    "archived": {},
    "reserved": RESERVED,
    "one_tile_turn_reload": dict(RESERVED, turn_tiles=True),
    "one_tile_turn_reuse": dict(RESERVED, turn_tiles=True, lhs_reuse=1),
    "reduced_rhs_control": RESERVED,
    "two_tile_pin": dict(RESERVED, lhs_reuse=2),
    "two_tile_turn": dict(RESERVED, turn_tiles=True, lhs_reuse=2),
}


class ObservedCalendar(ConsumerCalendar):
    def __init__(self, dma, result, rhs, quota):
        super().__init__(dma, result, rhs, quota)
        self.qkv_tile_writes = {}

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        assert self.qkv_tile_writes
        self.tile_times = {tile: max(finished[i] for i in writes) for tile, writes in self.qkv_tile_writes.items()}
        assert len({len(writes) for writes in self.qkv_tile_writes.values()}) == 1

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, first_full_tile=min(self.tile_times.values()), tile_zero=self.tile_times[0])


def candidate(shape, plan, comparison, profile, tail, old, mode, limit):
    options = dict(calendar_type=ObservedCalendar, qkv_route=MODES[mode])
    if mode.startswith("two_tile") or mode == "reduced_rhs_control":
        options["group_limit"] = limit
    cal, phase, suffix, retained, result_bytes, args = build_calendar(
        shape, plan, comparison, profile, tail, old["quota"], bool(old["retained"]), **options,
    )
    assert retained == old["retained"] and result_bytes + retained * shape.panels * BANK_WORD == old["result_bytes"]
    if mode in ("archived", "reserved", "one_tile_turn_reload", "one_tile_turn_reuse"):
        assert args == old["rhs_args"]
    assert args <= ARGUMENT_CAPACITY
    upper = [cal.simulate(p) for p in PRIORITIES]
    for row in upper:
        row["export"] = row["finish"] + suffix
        work = row["service_by_resource"]
        row["lower"] = suffix + max(row["critical_path"], *work.values())
        assert row["lower"] <= row["export"]
    winner = min(upper, key=lambda row: (row["export"], row["tile_zero"], row["policy"]))
    if mode == "archived":
        assert winner["export"] == old["ticks"]
        archived = next(row for row in upper if row["policy"] == old["policy"])
        assert archived["completions_sha256"] == old["completions_sha256"]
    return dict(order=old["order"], quota=old["quota"], retained=retained, result_bytes=old["result_bytes"],
                argument_bytes=args, mode=mode, best=winner, calendars=upper,
                hits=getattr(cal, "qkv_lhs_hits", ()),
                reads={kind: cal.bytes[kind] for kind in ("qkv_lhs", "retained_norm_load", "qkv_rhs")})


def compare(rows):
    schedules = [dict(mode=row["mode"], order=row["order"], quota=row["quota"], retained=row["retained"],
                      argument_bytes=row["argument_bytes"], result_bytes=row["result_bytes"], **cal)
                 for row in rows for cal in row["calendars"]]
    groups = {mode: [row for row in schedules if row["mode"] == mode] for mode in MODES}
    best = {mode: min(cases, key=lambda row: row["export"]) for mode, cases in groups.items()}
    library = [row for row in schedules if row["mode"] in ("archived", "reserved", "one_tile_turn_reload")]
    incumbent = min(library, key=lambda row: row["export"])
    deadline = incumbent["tile_zero"]
    eligible = {mode: min((row for row in cases if row["tile_zero"] <= deadline),
                          key=lambda row: row["export"], default=None) for mode, cases in groups.items()}
    return dict(best=best, incumbent=incumbent, tile_zero_deadline=deadline, deadline_eligible=eligible)


def evaluate(ports_filter):
    files = PRIOR, TIMED, INPUT, PARENT
    docs = {p: p.read_bytes() for p in files}
    old, timed, source, priced = (json.loads(docs[p]) for p in files)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    plans = {plan["order"]: plan for plan in timed["plans"]}
    limit = (ARGUMENT_CAPACITY - 2 * TILE * shape.panels * BANK_WORD) // (shape.panels * RHS_BLOCK)
    assert 0 < limit
    rows = []
    for case in old["profiles"]:
        if case["ports"] != ports_filter:
            continue
        profile = next(p for p in timed["results"] if p["ports"] == case["ports"])
        matches = {r["order"]: r for r in profile["comparison"]}
        tail = phased_tail(shape, priced["geometry"], profile)
        table = []
        for record in case["candidates"]:
            options = {}
            for mode in MODES:
                row = candidate(shape, plans[record["order"]], matches[record["order"]], profile, tail,
                                record, mode, limit)
                options[mode] = row
            for hit, miss in (("one_tile_turn_reuse", "one_tile_turn_reload"),
                              ("two_tile_pin", "reduced_rhs_control"), ("two_tile_turn", "reduced_rhs_control")):
                new, base = options[hit], options[miss]
                assert base["reads"]["qkv_rhs"] == new["reads"]["qkv_rhs"]
                saved = sum(base["reads"][key] - new["reads"][key]
                            for key in ("qkv_lhs", "retained_norm_load"))
                assert saved == shape.panels * BANK_WORD * sum(last-first for first, last in new["hits"])
            table.extend(options.values())
        findings = compare(table)
        print(case["ports"], {k: (v["export"], v["tile_zero"]) for k, v in findings["best"].items()},
              "deadline", findings["tile_zero_deadline"], flush=True)
        rows.append(dict(ports=case["ports"], single_width=tail["panel_group"], double_width=limit,
                         findings=findings, records=table))
    assert len(rows) == 1
    return dict(inputs={p.parent.name: sha256(docs[p]).hexdigest() for p in files}, results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.ports), indent=2) + "\n")


if __name__ == "__main__":
    main()
