"""Retain the original port order while recompiling tensor readiness dependencies."""

import argparse
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
import gzip
import json
from pathlib import Path

from check_transfer_insertion_windows import RecordSchedules, build_graph
from sana_cohort_qkv_release import ARCHIVE, CAPACITY, PARENT, RATES, ChainedProjection, make_fit, phased_tail, realize_fit, starters
from sana_qkv_prefix_issue import COHORT, ROUTES, QKVTrace, Shape
from sana_qkv_route_screen import recipe_rows
from sdxl_shared_bridge_window import ARCHIVE as SDXL_LAYOUTS, FRONTIER, COPY_STAGE, BridgeCalendar
from sdxl_shortcut_layer_calendar import RESULT_CAPACITY, replay


ROOT = Path(__file__).resolve().parents[1] / "reports/statistics"
SANA_REFERENCE = ROOT / "2026-12-20-sana-qkv-route-screen/verify.json"
SDXL_REFERENCE = ROOT / "2026-12-20-sdxl-shared-bridge-window/result.json.gz"
PAIRS = (("chunk_barrier", "prefix"), ("chunk_barrier_lhs", "prefix_lhs"),
         ("chunk_barrier_lhs", "prefix_reserved"), ("chunk_barrier_lhs", "subblock_reserved"),
         ("bulk", "prefix"))


class SDXLTrace(RecordSchedules, BridgeCalendar):
    pass


def identities(calendar):
    """Match the occurrence of each operation in the paired graph builders."""
    counts = Counter()
    keys = {}
    for i, (resource, ticks, kind, _) in enumerate(calendar.tasks):
        family = resource, kind
        key = *family, counts[family]
        counts[family] += 1
        keys[key] = i, ticks, frozenset(calendar.exclusive_accesses.get(i, ()))
    return keys


def map_tasks(old, new):
    source, target = identities(old), identities(new)
    if source.keys() != target.keys():
        return None, "different_operations"
    if any(entry[1:] != target[key][1:] for key, entry in source.items()):
        return None, "different_duration_or_port"
    return {entry[0]: target[key][0] for key, entry in source.items()}, None


def port_order(calendar, starts, mapping):
    ports = defaultdict(list)
    for i, (resource, ticks, _, _) in enumerate(calendar.tasks):
        if ticks:
            for port in {resource, *calendar.exclusive_accesses.get(i, ())}:
                ports[port].append(i)
    return {port: [mapping[i] for i in sorted(ids, key=starts.__getitem__)] for port, ids in ports.items()}



def cycle_summary(tasks, lanes, old_edges):
    parents = {i: set(t[3]) for i, t in enumerate(tasks)}
    resource_edges = defaultdict(set)
    for port, order in lanes.items():
        for left, right in zip(order, order[1:]):
            parents[right].add(left)
            resource_edges[left, right].add(port)
    try:
        TopologicalSorter(parents).prepare()
    except CycleError as error:
        cycle = error.args[1]
    else:
        raise AssertionError("an expected resource cycle was absent")
    arcs = list(zip(cycle, cycle[1:]))
    assert all(left in parents[right] for left, right in arcs)
    ports = sorted({port for arc in arcs for port in resource_edges[arc]})
    changed = [[tasks[left][2], tasks[right][2]] for left, right in arcs
               if left in tasks[right][3] and (left, right) not in old_edges]
    return dict(length=len(arcs), ports=ports, new_dependencies=changed)


def audit_transfer(calendar, lanes):
    graph = build_graph(calendar.tasks, lanes)
    if graph is None:
        return None
    work = Counter()
    for i, (resource, ticks, _, _) in enumerate(calendar.tasks):
        for port in {resource, *calendar.exclusive_accesses.get(i, ())}:
            work[port] += ticks
    starts = [finish - task[1] for finish, task in zip(graph["end"], calendar.tasks, strict=True)]
    calendar.audit(starts, graph["end"], work)
    return graph["end"]


def transfer(old, new, endpoints, suffix=0):
    mapping, cause = map_tasks(old, new)
    if cause:
        return dict(status=cause)
    if any({mapping[i] for i in older} != set(current) for older, current in endpoints.values()):
        return dict(status="different_readers")
    old_edges = {(mapping[p], mapping[i]) for i, t in enumerate(old.tasks) for p in t[3]}
    new_edges = {(p, i) for i, t in enumerate(new.tasks) for p in t[3]}
    variants = []
    for policy, (starts, ends) in old.traces.items():
        lanes = port_order(old, starts, mapping)
        finish = audit_transfer(new, lanes)
        if finish is None:
            variants.append(dict(policy=policy, status="cycle", cycle=cycle_summary(new.tasks, lanes, old_edges)))
            continue
        raw_metrics = {name: max(ends[i] for i in older) for name, (older, _) in endpoints.items()}
        mapped = {name: max(finish[i] for i in current) for name, (_, current) in endpoints.items()}
        # Final export includes the same serialized downstream work.
        raw_metrics["final"] += suffix
        mapped["final"] += suffix
        variants.append(dict(policy=policy, status="attained", old=raw_metrics, transferred=mapped))
    return dict(status="mapped", operations=len(mapping), added=len(new_edges-old_edges),
                removed=len(old_edges-new_edges), variants=variants)


def sana_endpoints(cal):
    raw = [i for i, t in enumerate(cal.tasks) if t[2] == "bridge_raw_store"]
    assert len(raw) == 1024
    return dict(first=[cal.tiles[0]], raw=raw, final=list(range(len(cal.tasks))))



def substitute_one_port(old, new, suffix):
    """Use one explicitly reoptimized order as a diagnostic, not as a forecast."""
    mapping, cause = map_tasks(old, new)
    assert cause is None
    before = port_order(old, old.traces["critical"][0], mapping)
    target = port_order(new, new.traces["critical"][0], dict(enumerate(range(len(new.tasks)))))
    cases = {}
    endpoints = sana_endpoints(new)
    for label in (*sorted(target), "all"):
        mixed = target if label == "all" else dict(before, **{label: target[label]})
        finish = audit_transfer(new, mixed)
        if finish is None:
            cases[label] = None
        else:
            cases[label] = {k: max(finish[i] for i in ids) for k, ids in endpoints.items()}
            cases[label]["final"] += suffix
    return cases


def sana():
    parent, geometry, receiver = [json.loads(p.read_bytes()) for p in (COHORT, ARCHIVE, PARENT)]
    shape = Shape(**geometry["shape"])
    narrow = next(r for r in geometry["results"] if r["profile"] == "narrow")
    capacity = next(r for r in narrow["capacities"] if r["capacity"] == CAPACITY)
    recipes = {name: plan for name, plan, approximated in starters(shape, capacity) if not approximated}
    tail = phased_tail(shape, receiver["geometry"], dict(zip(
        ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES, strict=True)))
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    cases = []
    diagnostics = None
    for case, original in recipe_rows(parent).items():
        label, retain, recycle = case
        models = {}
        for route in sorted({name for pair in PAIRS for name in pair}):
            cal = QKVTrace(original["quota"], ROUTES[route])
            add = {} if any(route == source for source, _ in PAIRS) else {"policies": ()}
            options = realize_fit(shape, make_fit(shape, recipes[label], original["quota"], False),
                                  label, False, original["quota"], retain, True, tail, cal,
                                  ChainedProjection, recycle=recycle, **add)
            assert options["traffic"] == original["traffic"]
            assert options["result_bytes"] == original["result_bytes"]
            assert options["unique_retained"] == original["unique_retained"]
            models[route] = cal
        for source, target in PAIRS:
            old, new = models[source], models[target]
            metrics = {k: (v, sana_endpoints(new)[k]) for k, v in sana_endpoints(old).items()}
            cases.append(dict(case=list(case), source=source, target=target,
                              **transfer(old, new, metrics, suffix)))
        if case == ("cohort", True, True):
            old, new = models["chunk_barrier"], models["prefix"]
            new.simulate("critical")
            diagnostics = substitute_one_port(old, new, suffix)
        print(label, retain, recycle, flush=True)
    # Comparison results are looked up only after all mapped schedules exist.
    reference = json.loads(SANA_REFERENCE.read_bytes())
    indexed = {(tuple(row["case"]), row["route"]): row for row in reference["records"]}
    deadline = reference["deadline"]
    for row in cases:
        for version in row.get("variants", ()):
            old = next(v for v in indexed[tuple(row["case"]), row["source"]]["schedules"]
                       if v["policy"] == version["policy"])
            if version["status"] == "attained":
                assert version["old"] == {k: old[k] for k in ("first", "raw", "final")}
                version["meets_deadlines"] = all(version["transferred"][k] <= v for k, v in deadline.items())
        row["explicit_target"] = indexed[tuple(row["case"]), row["target"]]["schedules"]
    return dict(deadline=deadline, incumbent=reference["incumbent"], oracle=reference["oracle"],
                diagnostic=diagnostics, cases=cases)


def shortcut_model(cut, archived, subdivide, deferred):
    built = []

    def make(dma, result, rhs):
        cal = SDXLTrace(dma, result, rhs, subdivide=subdivide)
        built.append(cal)
        return cal

    early, projected, raw = archived["static_counts"]
    placement = dict(early=early, projected_resident=projected, raw_resident=raw)
    extra = COPY_STAGE + raw * cut["k"] * 2
    assert archived["result_peak"] + extra <= RESULT_CAPACITY
    result = replay(cut, 32, 0, archived["cap"], placement, archived["order"],
                    archived["late_runs_first"], calendar_type=make, defer_projected_read=deferred)
    return built[0], result


def sdxl():
    configs = {row["name"]: row for row in json.loads(FRONTIER.read_bytes())["cuts"]}
    source = json.loads(SDXL_LAYOUTS.read_bytes())
    rows = []
    for archive in source["results"]:
        if archive["reader"] != 0:
            continue
        cut = configs[archive["cut"]]
        for index, layout in enumerate(archive["candidates"]):
            extra = COPY_STAGE + layout["static_counts"][2] * cut["k"] * 2
            if not layout["static_counts"][1] or layout["result_peak"] + extra > RESULT_CAPACITY:
                continue
            for sliced in (False, True):
                calendars, outcomes = zip(*(shortcut_model(cut, layout, sliced, deferred) for deferred in (False, True)))
                assert outcomes[0]["bytes"] == outcomes[1]["bytes"]
                for source_mode in (0, 1):
                    old = calendars[source_mode]
                    new = calendars[1 - source_mode]
                    old_fence, new_fence = ([i for i, task in enumerate(c.tasks) if task[2] == "spatial_fence"]
                                            for c in (old, new))
                    ends = dict(fence=(old_fence, new_fence),
                                final=(list(range(len(old.tasks))), list(range(len(new.tasks)))))
                    rows.append(dict(cut=cut["name"], layout=index, fragments=sliced, source_deferred=bool(source_mode),
                                     **transfer(old, new, ends)))
        print(cut["name"], len(rows), flush=True)
    reference = json.loads(gzip.decompress(SDXL_REFERENCE.read_bytes()))
    indexed = {(c["cut"], r["parent"], r["subdivide"], r["projected_deferred"]): r
               for c in reference["cases"] for r in c["cases"]}
    for row in rows:
        key = row["cut"], row["layout"], row["fragments"]
        old = indexed[(*key, row["source_deferred"])]
        new = indexed[(*key, not row["source_deferred"])]
        row["explicit_source"] = old["finish"]
        row["explicit_target"] = new["finish"]
        for version in row.get("variants", ()):
            if version["status"] == "attained" and version["policy"] == old["policy"]:
                assert version["old"]["final"] == old["finish"]
    return dict(cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("sana", "sdxl"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = sana() if args.cohort == "sana" else sdxl()
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
