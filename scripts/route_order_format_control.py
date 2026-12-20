"""Transfer the shared order across a validated feedback format change."""

import argparse
from copy import copy
from dataclasses import replace
import gzip
import json
from pathlib import Path

from check_transfer_insertion_windows import RecordSchedules, build_graph
from route_order_repair import objective, repair, schedule_repair, scores
from route_order_transfer import identities, port_order, sana_endpoints
from sana_feedback_format_service import (
    ARCHIVE, CUTOFF, GEOMETRY, GROUP, LINE, QUOTA, RATES, SECTOR, PackedCalendar, PackedProjection, Shape, actor,
    group_bytes, phased_tail, realize_fit, static_counts,
)


ROOT = Path(__file__).resolve().parents[1] / "reports/statistics"
PARENT = ROOT / "2026-12-20-sana-feedback-format-menu/formats.json.gz"


class FeedbackTrace(RecordSchedules, PackedCalendar):
    pass


def source_plan(shape, raw, tail, counts, capacity, hold, *, early=True, recycle=True):
    totals = [sum(group_bytes(n, "static") for group in cut for n in group) for cut in counts]
    original = raw.rows * shape.panels * SECTOR
    scratch = 2 * LINE if max(totals) != original else 0
    reservation = raw.result_bytes - original + max(totals) + scratch
    credit = max(0, raw.result_bytes - reservation) if hold else 0
    traffic = sum(totals) * 2 * (shape.rows // raw.rows)
    fit = replace(raw, result_bytes=reservation, feedback_bytes=traffic), None, 0
    cal = FeedbackTrace(counts, "static", 2, 0)
    result = realize_fit(shape, fit, "paid_512", True, QUOTA, True, early,
                         tail, cal, PackedProjection, recycle=recycle, capacity=capacity-credit)
    return cal, result, dict(reservation=reservation, feedback_traffic=traffic, held_credit=credit)


def shared_keys(old, new):
    before, after = identities(old), identities(new)
    assert before.keys() <= after.keys()
    new_tasks = set(after) - set(before)
    assert new_tasks and all(key[0] == "vector" and key[1] in ("encode_feedback", "decode_feedback") for key in new_tasks)
    changed = [key for key, entry in before.items() if entry[1:] != after[key][1:]]
    assert changed and all(key[1] in ("fp32_write", "fp32_read") for key in changed)
    assert all(before[key][-1] == after[key][-1] for key in changed)
    return {entry[0]: after[key][0] for key, entry in before.items()}, len(new_tasks), len(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort, resource = [json.loads(p.read_bytes()) for p in (ARCHIVE, GEOMETRY)]
    source = json.loads(gzip.decompress(PARENT.read_bytes()))
    anchor = source["controls"][0]["best"]
    assert all(row["passes"] == 16 and max(row["maximum"]) <= source["tolerance"] for row in anchor["cohort"])
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    groups = raw.rows // GROUP
    capacity = cohort["capacity"]
    tail = phased_tail(shape, cohort["receivers"], dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    old, source_result, raw_price = source_plan(shape, raw, tail, static_counts([0] * shape.panels, groups), capacity, True)
    ep = sana_endpoints(old)
    scores_old = {name: scores(times[1], ep, suffix) for name, times in old.traces.items()}
    policy = min((name for name, row in scores_old.items() if row["first"] <= CUTOFF),
                 key=lambda name: scores_old[name]["final"])
    assert scores_old[policy]["final"] == source_result["best"]["qk_export"]
    deadlines = dict(first=CUTOFF, raw=scores_old[policy]["raw"])
    packed = static_counts(anchor["pattern"], groups)
    cases = []
    for hold in (True, False):
        new, result, price = source_plan(shape, raw, tail, packed, capacity, hold)
        target = sana_endpoints(new)
        reference = [dict(policy=k, **scores(v[1], target, suffix)) for k, v in new.traces.items()]
        case = dict(hold_layout=hold, retained=result["retained"], **price,
                    reference=min(reference, key=lambda row: objective(row, deadlines)))
        if hold:
            assert source_result["retained"] == result["retained"]
            assert source_result["unique_retained"] == result["unique_retained"]
            mapping, codecs, resized = shared_keys(old, new)
            assert all({mapping[i] for i in ep[k]} == set(target[k]) for k in ("first", "raw"))
            lanes = port_order(old, old.traces[policy][0], mapping)
            preserved = build_graph(new.tasks, lanes)
            case.update(codec_jobs=codecs, resized_jobs=resized)
            if preserved is None:
                case["transfer"] = None
            else:
                finish = schedule_repair(new, preserved, lanes, ())
                case["transfer"] = scores(finish, target, suffix)
                if objective(case["transfer"], deadlines)[0]:
                    inherited = copy(new)
                    starts = [end - task[1] for end, task in zip(finish, new.tasks, strict=True)]
                    inherited.traces = {"transferred": (starts, finish)}
                    same_readers = {name: (ids, ids) for name, ids in target.items()}
                    case["repair"] = repair(inherited, new, same_readers, suffix, deadlines)
        cases.append(case)
    output = dict(numerical_source=str(PARENT.relative_to(ROOT)), checked_rows=64, pattern=anchor["pattern"],
                  source=scores_old[policy], source_reservation=raw_price["reservation"],
                  deadlines=deadlines, cases=cases)
    print(output, flush=True)
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
