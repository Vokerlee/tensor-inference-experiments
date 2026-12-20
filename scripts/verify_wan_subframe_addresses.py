"""Audit cyclic and compile-assigned addresses for exact Wan source portions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from wan_subframe_last_read import CHUNK, INPUT_PORT, PARTS, ROOT, SCRATCH, VECTOR, Model, Scenario


PARENT = ROOT / "reports/statistics/2026-12-20-wan-subframe-last-read/result.json"
LIMIT = 16 * 1024


def needed(model, source, done):
    return any(done[i] <= source % PARTS for i in model.readers[source // PARTS])


def free_pages(source_map, result_map, pages):
    width = CHUNK // VECTOR
    occupied = {word for start in source_map.values() for word in range(start, start + width)}
    assert len(occupied) == width * len(source_map)
    assert len(set(result_map.values())) == len(result_map) and not occupied.intersection(result_map.values())
    return set(range(pages)).difference(occupied, result_map.values())


class AddressModel(Model):
    """Keep contiguous source chunks and per-job results in fixed disjoint pools."""

    def __init__(self, route, scenario, split, source_slots, result_slots, ring):
        super().__init__(route, scenario, split)
        self.source_slots = source_slots
        self.result_slots = result_slots
        self.ring = ring

    def choices(self, state, time, *, dispatch_only=False):
        admitted, done = state
        raw = self.source_live(admitted, done)
        live = self.live(admitted, done)
        results = live - SCRATCH - raw
        for after, finish, action, peak, feedback, blocks in super().choices(
                state, time, dispatch_only=dispatch_only):
            if action is None:
                if raw == self.source_slots * CHUNK:
                    continue
                previous = admitted - self.source_slots
                if self.ring and previous >= 0 and needed(self, previous, done):
                    continue
            elif results + peak - live > self.result_slots * VECTOR:
                continue
            yield after, finish, action, peak, feedback, blocks


def audit_addresses(model, calendar, source_slots, result_slots, ring, *, shared=None, high_result=False):
    """Replay concrete source and result ownership from all last readers."""
    source_map, result_map = {}, {}
    admitted = 0
    done = [0] * len(model.jobs)
    job_ids = {job.name: i for i, job in enumerate(model.jobs)}
    highest = dict(raw=0, result=0)
    occupied = dict(raw=0, result=0)
    while_live_predecessor = 0
    history = []
    for start, finish, name, (begin, end), live in calendar:
        if name == "intake":
            assert admitted == begin * PARTS + end and start == model.arrivals[admitted]
            if admitted and admitted - 1 in source_map:
                while_live_predecessor += 1
            if shared is not None:
                free = free_pages(source_map, result_map, shared)
                width = CHUNK // VECTOR
                address = next((base for base in sorted(free)
                                if all(word in free for word in range(base, base + width))), None)
                if address is None:
                    return None
            elif ring:
                address = admitted % source_slots
                assert address not in source_map.values()
            else:
                free = set(range(source_slots)).difference(source_map.values())
                assert free
                address = min(free)
            source_map[admitted] = address
            history.append((start, admitted, address))
            highest["raw"] = max(highest["raw"], address + 1)
            admitted += 1
        else:
            i = job_ids[name]
            job = model.jobs[i]
            assert done[i] == begin and all(done[p] == model.sizes[p] for p in job.parents)
            if not begin:
                assert all(p in result_map for p in job.parents)
            assert all(frame * PARTS + portion in source_map for frame in job.frames
                       for portion in range(begin, end))
            if job.bytes_out and not begin:
                assert job.bytes_out == VECTOR
                old = next((p for p in job.parents
                            if model.jobs[p].bytes_out >= job.bytes_out
                            and all(j == i or done[j] for j in model.children[p])), None)
                if old is not None:
                    result_map[i] = result_map.pop(old)
                else:
                    if shared is not None:
                        free = free_pages(source_map, result_map, shared)
                        if not free:
                            return None
                    else:
                        free = set(range(result_slots)).difference(result_map.values())
                        assert free
                    result_map[i] = max(free) if high_result else min(free)
                highest["result"] = max(highest["result"], result_map[i] + 1)
            if job.bytes_out:
                assert i in result_map
        occupied["raw"] = max(occupied["raw"], len(source_map))
        occupied["result"] = max(occupied["result"], len(result_map))
        assert live == SCRATCH + len(source_map) * CHUNK + len(result_map) * VECTOR
        if name != "intake":
            done[i] = end
            source_map = {s: address for s, address in source_map.items() if needed(model, s, done)}
            result_map = {j: address for j, address in result_map.items()
                          if any(not done[child] for child in model.children[j])}
    assert not result_map and not source_map and tuple(done) == model.sizes
    return dict(highest=highest, occupied=occupied, live_predecessors=while_live_predecessor, source_addresses=history)


def forced_ring_collisions(model):
    """Use only the last required input time and one reader's own service."""
    forced = {}
    for slots in range(1, (LIMIT - SCRATCH) // CHUNK + 1):
        for incoming in range(slots, len(model.arrivals)):
            source = incoming - slots
            part = source % PARTS
            begin, end = (part, part + 1) if model.split else (0, PARTS)
            for i in model.readers[source // PARTS]:
                job = model.jobs[i]
                last_input = model.arrivals[max(job.frames) * PARTS + end - 1] + CHUNK // INPUT_PORT
                cost = job.math_ticks * (end - begin) // PARTS + model.source_read_ticks(job, begin, end)
                if last_input + cost > model.arrivals[incoming]:
                    forced[slots] = dict(old=source, new=incoming, reader=job.name,
                                         earliest_finish=last_input + cost, overwrite=model.arrivals[incoming])
                    break
            if slots in forced:
                break
    return forced


def evaluate(item, fastest):
    route, split = item["route"], item["split"]
    scenario = Scenario(**item["scenario"])
    reference = item["minimum"]
    core = Model(route, scenario, split)
    direct = audit_addresses(core, reference["calendar"], len(core.arrivals), len(core.jobs), False)
    first_fit = SCRATCH + direct["highest"]["raw"] * CHUNK + direct["highest"]["result"] * VECTOR
    shared = [
        {"mode": "upward" if not high else "opposite",
         "audit": audit_addresses(core, reference["calendar"], 0, 0, False,
                                  shared=(reference["capacity"] - SCRATCH) // VECTOR, high_result=high)}
        for high in (False, True)
    ]
    forced = forced_ring_collisions(core)
    checked = {}

    def solve(source_slots, result_slots, ring):
        key = source_slots, result_slots, ring
        if key not in checked:
            capacity = SCRATCH + source_slots * CHUNK + result_slots * VECTOR
            trial = Scenario(scenario.pitch, scenario.separation, capacity, scenario.read)
            model = AddressModel(route, trial, split, source_slots, result_slots, ring)
            answer = model.solve()
            model.live.cache_clear()
            if answer["feasible"]:
                assert not ring or source_slots not in forced
                trace = audit_addresses(model, answer.pop("calendar"), source_slots, result_slots, ring)
                answer["address_audit"] = trace
            checked[key] = dict(capacity=capacity, **answer)
        return checked[key]

    def winners(ring):
        decisions = {"minimum": None, "preserve_fastest": None}
        for source_slots in range(1, (LIMIT - SCRATCH) // CHUNK + 1):
            largest = (LIMIT - SCRATCH - source_slots * CHUNK) // VECTOR
            if largest < 1:
                continue
            upper_bound = solve(source_slots, largest, ring)
            if not upper_bound["feasible"]:
                continue
            for key, target in (("minimum", float("inf")), ("preserve_fastest", fastest)):
                if upper_bound["finish"] > target:
                    continue
                left, right = 0, largest
                while right - left > 1:
                    middle = (left + right) // 2
                    result = solve(source_slots, middle, ring)
                    if result["feasible"] and result["finish"] <= target:
                        right = middle
                    else:
                        left = middle
                choice = dict(source_slots=source_slots, result_slots=right, **solve(source_slots, right, ring))
                incumbent = decisions[key]
                if incumbent is None or (choice["capacity"], choice["finish"]) < (
                        incumbent["capacity"], incumbent["finish"]):
                    decisions[key] = choice
        return decisions

    reusable = winners(False)
    cyclic = winners(True)
    for option in ("minimum", "preserve_fastest"):
        if cyclic[option] is not None:
            assert reusable[option] is not None and reusable[option]["capacity"] <= cyclic[option]["capacity"]
        if reusable[option] is not None:
            assert reference["capacity"] <= reusable[option]["capacity"]
    return dict(route=route, scenario=item["scenario"], split=split, absolute_fastest=fastest,
                shared_logical_minimum=reference["capacity"], archived_first_fit=first_fit,
                archive_audit=direct, shared_witnesses=shared, forced_ring_collisions=forced, reusable=reusable, cyclic=cyclic, exact_checks=len(checked))


def run(route):
    content = PARENT.read_bytes()
    archived = json.loads(content)
    rows = []
    for item in archived["minima"]:
        if item["route"] != route:
            continue
        matched = next(row for row in archived["results"]
                       if row["route"] == item["route"] and row["scenario"] == item["scenario"])
        fastest = next(row["finish"] for row in matched["comparison"]
                       if row["split"] == item["split"] and row["feedback"] and not row["programs"])
        result = evaluate(item, fastest)
        rows.append(result)
        print(route, item["scenario"]["separation"], item["split"], result["exact_checks"], flush=True)
    assert len(rows) == 4
    return dict(parent_sha256=sha256(content).hexdigest(), results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("direct", "winograd"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.route), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
