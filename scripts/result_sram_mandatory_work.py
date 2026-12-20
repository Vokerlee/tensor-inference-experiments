"""Screen archived placement families with distinct predecessor and successor service."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from pathlib import Path

from gradient_result_port import TracedCalendar
from gradient_streamed_landing import exact_source, independent_source, make_calendar, prepare
from residual_k_service_calendar import Shape
from result_sram_route_certificate import GRADIENT, PARENT, SANA, PricedResult, classify, floors
from sana_native_receiver import phased_tail
from sana_ordered_consumer import INPUT, REPORTS, TIMED
from sana_retained_qkv import build_calendar


PRIOR = REPORTS / "2026-12-20-result-sram-route-certificate/result.json"


def causal_work(tasks, edges, order, group):
    """Bound the work strictly before or after a task, with no route schedule."""
    bound = [0] * len(tasks)
    weighted_masks = defaultdict(Counter)
    for i, (resource, ticks, _, _) in enumerate(tasks):
        if ticks:
            weighted_masks[group(i), resource][ticks] |= 1 << i

    for (phase, _), masks in weighted_masks.items():
        relevant = 0
        for mask in masks.values():
            relevant |= mask
        users = Counter(parent for i in order if group(i) == phase for parent in edges[i])
        live = {}
        for i in order:
            if group(i) != phase:
                continue
            ancestors = 0
            for parent in edges[i]:
                ancestors |= live[parent]
                users[parent] -= 1
                if not users[parent]:
                    live.pop(parent)
            bound[i] = max(bound[i], sum(ticks * (mask & ancestors).bit_count()
                                         for ticks, mask in masks.items()))
            if users[i]:
                live[i] = ancestors | (relevant & (1 << i))
        assert not live
    return bound


def anchored_window(jobs):
    """Return a verifiable release + port work + tail witness."""
    if not jobs:
        return dict(lower=0, head=0, tail=0, work=0)
    ordered = sorted(jobs)
    ready = []
    time = index = 0
    best, anchor_tail = 0, 0
    while index < len(ordered) or ready:
        if not ready:
            time = max(time, ordered[index][0])
        while index < len(ordered) and ordered[index][0] <= time:
            _, tail, ticks = ordered[index]
            heapq.heappush(ready, (-tail, ticks))
            index += 1
        tail, ticks = heapq.heappop(ready)
        end = time + ticks
        if index < len(ordered) and ordered[index][0] < end:
            time = ordered[index][0]
            heapq.heappush(ready, (tail, end - time))
        else:
            time = end
            if end - tail > best:
                best, anchor_tail = end - tail, -tail

    # Only the explicit witness supports the bound. Verify it by collecting
    # every task with release and tail at least those used in the witness.
    work = 0
    proof = dict(lower=0, head=0, tail=anchor_tail, work=0)
    for release, tail, ticks in reversed(ordered):
        if tail >= anchor_tail:
            work += ticks
            total = release + work + anchor_tail
            if total > proof["lower"]:
                proof.update(lower=total, head=release, work=work)
    assert proof["lower"] == best
    assert proof["work"] == sum(ticks for release, tail, ticks in ordered
                                if release >= proof["head"] and tail >= proof["tail"])
    return proof


def stronger_floors(tasks, phase):
    def group(i):
        return int(i > phase)

    order = range(len(tasks))
    forward = [[j for j in job[3] if group(j) == group(i)] for i, job in enumerate(tasks)]
    backward = [[] for _ in tasks]
    for i, parents in enumerate(forward):
        for j in parents:
            assert j < i
            backward[j].append(i)
    head_work = causal_work(tasks, forward, order, group)
    reversed_order = order[::-1]
    tail_work = causal_work(tasks, backward, reversed_order, group)
    head = [0] * len(tasks)
    tail = [0] * len(tasks)
    path_head = [0] * len(tasks)
    path_tail = [0] * len(tasks)
    for edges, work, sequence, improved, plain in (
        (forward, head_work, order, head, path_head),
        (backward, tail_work, reversed_order, tail, path_tail),
    ):
        for i in sequence:
            improved[i] = max(work[i], max((improved[j] + tasks[j][1] for j in edges[i]), default=0))
            plain[i] = max((plain[j] + tasks[j][1] for j in edges[i]), default=0)
    paths = [0, 0]
    jobs = [defaultdict(list), defaultdict(list)]
    unrestricted = [defaultdict(list), defaultdict(list)]
    for i, (resource, ticks, _, _) in enumerate(tasks):
        phase_id = group(i)
        paths[phase_id] = max(paths[phase_id], head[i] + ticks + tail[i])
        if ticks:
            jobs[phase_id][resource].append((head[i], tail[i], ticks))
            unrestricted[phase_id][resource].append((path_head[i], path_tail[i], ticks))
    per_phase = [{resource: anchored_window(rows) for resource, rows in family.items()} for family in jobs]
    exact_path = sum(max((anchored_window(rows)["lower"] for rows in family.values()), default=0)
                     for family in unrestricted)
    combined = sum(max([path, *(proof["lower"] for proof in windows.values())])
                   for path, windows in zip(paths, per_phase))
    return dict(exact_path_window=exact_path, causal_lower=combined, proofs=per_phase, paths=paths)


def compare(rows):
    routes = sorted({row["route"] for row in rows})
    choices = {}
    for bound in ("original_lower", "exact_path_window", "causal_lower"):
        intervals = {route: (
            min(row[bound] for row in rows if row["route"] == route),
            min(row["upper"] for row in rows if row["route"] == route),
        ) for route in routes}
        decision = classify(intervals)
        assert decision in (None, min(intervals, key=lambda route: intervals[route][1]))
        choices[bound] = dict(intervals=intervals, decision=decision)
    return choices


def check_sana(old, profile_filter=None):
    timed, source, priced = (json.loads(p.read_bytes()) for p in (TIMED, INPUT, PARENT))
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == 128 and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    plans = {plan["order"]: plan for plan in timed["plans"]}
    for archived in old["transfer"]:
        if profile_filter is not None and archived["profile"] != profile_filter:
            continue
        profile = next(p for p in timed["results"] if p["ports"] == archived["profile"])
        comparisons = {row["order"]: row for row in profile["comparison"]}
        tail = phased_tail(shape, priced["geometry"], profile)
        rate = archived["bridge_rate"]
        rows = []
        for record in archived["candidates"]:
            order = record["order"]

            def make(dma, result, rhs, quota):
                return PricedResult(dma, result, rhs, quota, rate)
            cal, phase, suffix, *_ = build_calendar(
                shape, plans[order], comparisons[order], profile, tail, record["quota"],
                record["route"] == "result", calendar_type=make)
            baseline = floors(cal.tasks, phase)[2] + suffix
            assert baseline == record["window_lower"]
            row = stronger_floors(cal.tasks, phase)
            for key in ("exact_path_window", "causal_lower"):
                row[key] += suffix
            row.update(route=record["route"], order=order, quota=record["quota"],
                       original_lower=baseline, upper=record["witness"], suffix=suffix)
            assert baseline <= row["exact_path_window"] <= row["causal_lower"] <= row["upper"]
            rows.append(row)
        choices = compare(rows)
        print("SANA", archived["profile"], rate, choices, flush=True)
        yield dict(profile=archived["profile"], bridge_rate=rate, choices=choices, rows=rows)


class MeasuredCalendar(TracedCalendar):
    """Compute bounds on the published graph before replaying its witness order."""

    def simulate(self, policy, capture_rows=False):
        if not hasattr(self, "bounds"):
            self.bounds = stronger_floors(self.tasks, len(self.tasks) - 1)
        result = super().simulate(policy, capture_rows)
        assert self.bounds["causal_lower"] <= result["finish"]
        return dict(**result, bounds=self.bounds)


def check_convnext(old):
    streamed = json.loads((GRADIENT.parent.parent / "2026-12-20-gradient-streamed-landing/result.json").read_bytes())
    primary, capture = exact_source([streamed["cohorts"][0]["offset"]])
    independent, transfer = independent_source()
    assert capture == old["capture"] and transfer == old["transfer"]
    for name, source in (("primary", primary[0]), ("independent", independent)):
        prepared = prepare(source)
        for profile in old[name]:
            rate = profile["result_rate"]
            rows = []
            for r in profile["candidates"]:
                result = make_calendar(
                    source, prepared, r["traversal"], r["backing_rate"], r["packed"], r["slots"],
                    r["placement"], result_rate=rate, spill_port=r["spill_port"], calendar_type=MeasuredCalendar)
                assert all(result[key] == r[key] for key in ("finish", "peak", "completions_sha256"))
                lower = max(r["service_by_resource"].values())
                bounds = result["bounds"]
                assert lower <= bounds["exact_path_window"] <= bounds["causal_lower"] <= r["finish"]
                rows.append(dict(**bounds, route="packed" if r["packed"] else r["spill_port"] + "_raw",
                                 original_lower=lower, upper=r["finish"], traversal=r["traversal"],
                                 placement=r["placement"], slots=r["slots"]))
            choices = compare(rows)
            print("ConvNeXt", name, rate, choices, flush=True)
            yield dict(cohort=name, result_rate=rate, choices=choices, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=("all", "narrow", "wide", "convnext"), default="all")
    args = parser.parse_args()
    inputs = {p.parent.name: sha256(p.read_bytes()).hexdigest() for p in (PRIOR, GRADIENT, TIMED, INPUT, PARENT)}
    sana = []
    convnext = []
    if args.cohort != "convnext":
        profile_filter = None if args.cohort == "all" else args.cohort
        sana = list(check_sana(json.loads(PRIOR.read_bytes()), profile_filter))
    if args.cohort in ("all", "convnext"):
        convnext = list(check_convnext(json.loads(GRADIENT.read_bytes())))
    output = dict(inputs=inputs, sana=sana, convnext=convnext)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
