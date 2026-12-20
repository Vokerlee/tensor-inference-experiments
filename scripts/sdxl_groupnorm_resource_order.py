"""Attribute SDXL streaming deadlines to work removal and resource order."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import gzip
import json
from pathlib import Path

from sdxl_groupnorm_stream import CONTROL, PanelPreparation, StreamCalendar
from sdxl_groupnorm_prefix_window import DEPENDENCY, ROOT, replay


REFERENCE = ROOT / "reports/statistics/2026-12-20-sdxl-groupnorm-stream/result.json.gz"
GROUP_PREPARATION = ("first_input_", "low_input_", "high_input_")
REMOVED_TRANSFERS = ("_raw_stage", "_normalize_read")
REMOVED_OPERATIONS = (*REMOVED_TRANSFERS, "_nchw_pack")
SCHEDULE_FIELDS = ("finish", "first_full_row", "completions_sha256", "service_by_resource",
                   "argument_peak", "result_peak", "bytes")


class CapturedCalendar(StreamCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.observed = started, finished


def order_by_resource(cal):
    started, _ = cal.observed
    ordered = defaultdict(list)
    for i, (resource, ticks, _, _) in enumerate(cal.tasks):
        if ticks:
            ordered[resource].append(i)
    for order in ordered.values():
        order.sort(key=started.__getitem__)
    return ordered


def operation_ids(cal, *, map_fusion=False):
    """Match the same logical operation and occurrence across two routes."""
    counts = Counter()
    keys = {}
    for i, (_, ticks, kind, _) in enumerate(cal.tasks):
        if map_fusion and kind.startswith(GROUP_PREPARATION) and kind.endswith(REMOVED_OPERATIONS):
            continue
        if map_fusion and kind.endswith("_pack_activate"):
            kind = kind.removesuffix("_pack_activate") + "_activate"
        if ticks or kind == "row_ready":
            keys[i] = kind, counts[kind]
            counts[kind] += 1
    return keys


def frozen_order(cal, orders, *, free_transfers=False):
    """Retiming under precedence, including observed exclusive-resource order."""
    durations = [0 if free_transfers and kind.startswith(GROUP_PREPARATION)
                 and kind.endswith(REMOVED_TRANSFERS) else ticks for _, ticks, kind, _ in cal.tasks]
    parents = [set(parents) for _, _, _, parents in cal.tasks]
    for order in orders.values():
        for pred, after in zip(order, order[1:]):
            parents[after].add(pred)
    children = [[] for _ in parents]
    waiting = [len(deps) for deps in parents]
    for i, deps in enumerate(parents):
        for pred in deps:
            children[pred].append(i)
    ready = deque(i for i, n in enumerate(waiting) if not n)
    started = [0] * len(parents)
    finished = [None] * len(parents)
    work = Counter()
    while ready:
        i = ready.popleft()
        duration = durations[i]
        resource = cal.tasks[i][0]
        if resource not in orders and duration:
            # Partial freezing is a feasibility certificate for the
            # full order only when the unfrozen ports also get a schedule.
            raise ValueError(f"unassigned resource {resource}")
        work[resource] += duration
        finished[i] = started[i] + duration
        for other in children[i]:
            started[other] = max(started[other], finished[i])
            waiting[other] -= 1
            if waiting[other] == 0:
                ready.append(other)
    if any(waiting):
        # Record one directed cycle using only unfinished predecessor edges.
        seen = {}
        chain = []
        current = next(i for i, n in enumerate(waiting) if n)
        while current not in seen:
            seen[current] = len(chain)
            chain.append(current)
            current = min(i for i in parents[current] if waiting[i])
        cycle = chain[seen[current]:]
        return dict(cycle=[dict(task=i, resource=cal.tasks[i][0], kind=cal.tasks[i][2],
                                edge="graph" if pred in cal.tasks[i][3] else "resource_order")
                           for i, pred in zip(cycle, cycle[1:] + cycle[:1])])
    if not free_transfers:
        cal.audit(started, finished, work)
    outputs = [finished[i] for i, task in enumerate(cal.tasks) if task[2] == "row_ready"]
    return dict(finish=max(finished), first_full_row=min(outputs), output_ready=outputs,
                service_by_resource=dict(work),
                completions_sha256=sha256(json.dumps(finished, separators=(",", ":")).encode()).hexdigest())


def capture(contract, plan, mode, tails, dma):
    calendars = []

    def make_calendar(*args):
        cal = CapturedCalendar(*args)
        calendars.append(cal)
        return cal

    measured = replay(contract, dma, tails, tuple(plan["admissions"]), tuple(plan["spilled"]),
                      plan["prepared"], plan["shortcut_before"], plan["early_shortcut"], plan["compact"],
                      calendar_type=make_calendar, priorities=(plan["policy"],),
                      prepare_panel=lambda cal: PanelPreparation(cal, mode, True))
    return calendars[0], measured


def compare(contract, menu):
    tails, dma = menu["tails"], menu["dma"]
    chunked = menu["best"]["chunked"]["protected"]
    fused = menu["best"]["fused"]["protected"]
    placement_fields = ("admissions", "spilled", "prepared", "early_shortcut", "compact", "policy")
    assert all(chunked[key] == fused[key] for key in placement_fields)
    assert not chunked["shortcut_before"] and fused["shortcut_before"]
    factorial = {}
    calendars = {}
    for mode in ("chunked", "fused"):
        for placement in (chunked, fused):
            case = next(row for row in menu["options"]
                        if row["mode"] == mode and row["prior_index"] == placement["prior_index"])
            cal, measured = capture(contract, case, mode, tails, dma)
            assert all(measured[key] == case[key] for key in SCHEDULE_FIELDS)
            assert measured["events"] == case["events"]
            assert all(case[key] == chunked[key] for key in placement_fields)
            assert all(case[key] == chunked[key] for key in ("argument_peak", "result_peak", "source_bytes"))
            key = f"{mode}_{'shortcut_first' if case['shortcut_before'] else 'conv2_first'}"
            calendars[key] = cal, measured
            factorial[key] = dict(finish=case["finish"], first_full_row=case["first_full_row"],
                                  policy=case["policy"], prior_index=case["prior_index"])

    base_cal, base_measured = calendars["chunked_conv2_first"]
    fused_cal, fused_measured = calendars["fused_conv2_first"]
    base_order = order_by_resource(base_cal)
    actual_fused_order = order_by_resource(fused_cal)
    base_frozen = frozen_order(base_cal, base_order)
    actual_fused_frozen = frozen_order(fused_cal, actual_fused_order)
    for recalculated, measured in ((base_frozen, base_measured), (actual_fused_frozen, fused_measured)):
        for field in ("finish", "first_full_row", "completions_sha256", "service_by_resource"):
            assert recalculated[field] == measured[field]
    zero_transfers = frozen_order(base_cal, base_order, free_transfers=True)
    assert "cycle" not in zero_transfers
    assert zero_transfers["service_by_resource"] == actual_fused_frozen["service_by_resource"]
    assert base_frozen["service_by_resource"]["argument"] - zero_transfers["service_by_resource"]["argument"] == 9280

    base_keys = operation_ids(base_cal, map_fusion=True)
    fused_keys = {key: i for i, key in operation_ids(fused_cal, map_fusion=True).items()}
    assert set(base_keys.values()) == set(fused_keys)
    projected = {resource: [fused_keys[base_keys[i]] for i in order if i in base_keys]
                 for resource, order in base_order.items()}
    for resource, order in actual_fused_order.items():
        assert sorted(projected[resource]) == sorted(order)
    frozen_fusion = frozen_order(fused_cal, projected)
    release_one = {resource: frozen_order(fused_cal, {**projected, resource: actual_fused_order[resource]})
                   for resource in sorted(actual_fused_order) if projected[resource] != actual_fused_order[resource]}
    keep_one = {resource: frozen_order(fused_cal, {**actual_fused_order, resource: projected[resource]})
                for resource in release_one}
    return dict(dma=dma, tails=tails, base_index=chunked["prior_index"], global_fused_index=fused["prior_index"],
                factorial=factorial, baseline=base_frozen, free_local_transfers=zero_transfers, projected_fusion=frozen_fusion,
                matching_fusion=actual_fused_frozen, replace_one_order=release_one, preserve_one_order=keep_one)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archived_bytes = REFERENCE.read_bytes()
    archived = json.loads(gzip.decompress(archived_bytes))
    contract = next(c for c in next(c for c in json.loads(DEPENDENCY.read_bytes())["cases"] if c["k"] == 512)
                    ["contracts"] if c["order"] == "channel_first")
    cases = [compare(contract, row) for row in archived
             if row.get("banked", False) and row["dma"] == 32]
    assert sorted(row["tails"] for row in cases) == [2, 4]
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(archived_bytes).hexdigest(),
                                          prefix_sha256=sha256(CONTROL.read_bytes()).hexdigest(),
                                          cases=cases), separators=(",", ":")))


if __name__ == "__main__":
    main()
