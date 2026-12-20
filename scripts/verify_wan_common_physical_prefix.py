"""Recover one placed prefix for two exact Wan frame-placement continuations."""

import argparse
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
from heapq import heappop, heappush
from pathlib import Path
import json

from wan_frame_observation_deadline import INITIAL, PARENT, decode, latest_arrival, make_model
from wan_joint_frame_window import MODES, Lifetime, action_subject, physical_trace, place_intervals
from wan_window_reader_calendar import FRAMES, RAW_FRAME, SCRATCH


BOUND = PARENT.parent.parent / "2026-12-20-wan-prefix-work-bound/result.json.gz"
STATIC = PARENT.parent.parent / "2026-12-20-wan-frame-observation-deadline/deadlines.json.gz"


def event(model, before, after, start, finish, name, peak, backing):
    frame = action_subject(before, after, name)
    time = model.pitch * frame if name.startswith("arrive") else start
    return dict(name=name, frame=frame, start=time, finish=finish, peak=peak, backing=backing)


def reached_prefix(model, count, reveal):
    best = {INITIAL: 0}
    parent = {}
    pending = [(0, INITIAL)]
    while pending:
        time, state = heappop(pending)
        if time != best[state]:
            continue
        for after, finish, name, peak, backing in model.transitions(state, time):
            if after[0] > count or finish > reveal or finish >= best.get(after, reveal + 1):
                continue
            best[after] = finish
            parent[after] = state, event(model, state, after, time, finish, name, peak, backing)
            heappush(pending, (finish, after))
    return {state: time for state, time in best.items() if state[0] == count}, parent


def path_before(parent, state):
    path = []
    while state != INITIAL:
        state, action = parent[state]
        path.append(action)
    return list(reversed(path))


def continuation(model, state, start, deadline, limit):
    assert limit(state) >= start
    path = []
    time = start
    while state[:2] != (FRAMES, model.complete):
        legal = [(after, finish, name, peak, backing)
                 for after, finish, name, peak, backing in model.transitions(state, time)
                 if finish <= deadline and limit(after) >= finish]
        assert legal
        after, finish, name, peak, backing = min(legal, key=lambda row: (row[1], row[2], row[0]))
        path.append(event(model, state, after, time, finish, name, peak, backing))
        state, time = after, finish
    assert time == deadline
    return path


def temporal_overlap(a, b):
    return a.start < b.end and b.start < a.end


def labelled(left, right, boundary):
    """Treat all objects allocated before divergence as the same variables."""
    inputs = []
    for world, trace in enumerate((left, right)):
        inputs.append({item.label if item.start < boundary else f"{world}/{item.label}": item
                       for item in trace})
    common = set.intersection(*(set(trace) for trace in inputs))
    assert common == {key for key, value in inputs[0].items() if value.start < boundary}
    for key in common:
        a, b = [trace[key] for trace in inputs]
        assert (a.start, a.step, a.size) == (b.start, b.step, b.size)
        assert a.end == b.end or min(a.end, b.end) >= boundary
    keys = sorted(set.union(*(set(trace) for trace in inputs)))
    positions = {key: i for i, key in enumerate(keys)}
    conflicts = set()
    for trace in inputs:
        for i, a in enumerate(trace):
            for b in list(trace)[:i]:
                if temporal_overlap(trace[a], trace[b]):
                    conflicts.add(tuple(sorted((positions[a], positions[b]))))
    merged = []
    for key in keys:
        samples = [trace[key] for trace in inputs if key in trace]
        a = samples[0]
        merged.append(Lifetime(key, a.start, max(value.end for value in samples), a.size, a.step))
    return merged, conflicts, common


def first_fit(trace, capacity, *, opposed=False):
    """A fixed online allocator using only births and releases so far."""
    placed = {}
    for value in sorted(trace, key=lambda obj: (obj.start, obj.label)):
        live = [(other, address) for other, address in placed.values() if other.end > value.start]
        offsets = range((SCRATCH + value.step - 1) // value.step * value.step,
                        capacity - value.size + 1, value.step)
        if opposed and value.size < RAW_FRAME:
            offsets = reversed(offsets)
        for offset in offsets:
            if all(other.size + address <= offset or offset + value.size <= address for other, address in live):
                placed[value.label] = value, offset
                break
        else:
            return dict(status="infeasible", first_miss=value.label, alloc_event=value.start)
    return dict(status="feasible", addresses={key: offset for key, (_, offset) in placed.items()})


@lru_cache(maxsize=24)
def mode_table(pitch, capacity, port, sizes, deadline):
    profile = dict(pitch=pitch, capacity=capacity, read_port=port)
    model = make_model(profile, sizes=sizes)
    latest = latest_arrival(model, deadline)
    best = {(INITIAL, 0): 0}
    queue = [(0, INITIAL, 0)]
    modes = {}
    while queue:
        tick, state, signature = heappop(queue)
        if tick != best[state, signature]:
            continue
        if state[:2] == (FRAMES, model.complete):
            modes.setdefault(signature, tick)
            continue
        for after, finish, name, _, _ in model.transitions(state, tick):
            if finish > deadline or latest(after) < finish:
                continue
            code = signature
            if name in MODES[1:]:
                code |= MODES.index(name) << (2 * action_subject(state, after, name))
            key = after, code
            if finish < best.get(key, deadline + 1):
                best[key] = finish
                heappush(queue, (finish, after, code))
                if len(best) >= 150_000:
                    latest.cache_clear()
                    return None
    latest.cache_clear()
    return modes


def fixed_modes(case, archive, saved_modes):
    worlds = [archive["original"], archive["replaced"]]
    target = archive["optimum"]
    controls = []
    for mode in (tuple(saved_modes), ("arrive-backed",) * FRAMES):
        results = [make_model(case, sizes=sizes, placement=mode).solve() for sizes in worlds]
        if all(row["feasible"] for row in results):
            times = [row["finish"] for row in results]
            regret = max(tick - base for tick, base in zip(times, target, strict=True))
            controls.append(dict(modes=mode, times=times, maximum_regret=regret))
    best_known = min(controls, key=lambda row: (row["maximum_regret"], sum(row["times"])))
    upper = best_known["maximum_regret"]
    exact_lower = 0
    for extra in sorted({min(x, upper) for x in (0, 1, 2, 4, 8, 16, 32, 64, upper)}):
        signatures = [mode_table(case["pitch"], case["capacity"], case["read_port"], tuple(sizes), tick + extra)
                      for sizes, tick in zip(worlds, target, strict=True)]
        if any(rows is None for rows in signatures):
            break
        assert all(min(rows.values()) == tick for rows, tick in zip(signatures, target, strict=True))
        common = set(signatures[0]) & set(signatures[1])
        if not common:
            exact_lower = extra + 1
            continue
        def score(code):
            pieces = [rows[code] - base for rows, base in zip(signatures, target, strict=True)]
            return max(pieces), sum(pieces), code
        best = min(common, key=score)
        times = [rows[best] for rows in signatures]
        result = dict(modes=decode(best), times=times, maximum_regret=score(best)[0])
        return dict(lower=score(best)[0], upper=result, exact=True, common_signatures=len(common))
    return dict(lower=exact_lower, upper=best_known, exact=False)


def compare(case, parent, saved_modes):
    preserved, reveal, deadlines = (parent[k] for k in ("preserved", "reveal", "deadlines"))
    archive = parent["archive"]
    models = [make_model(case, sizes=archive[k]) for k in ("original", "replaced")]
    frontier, predecessors = reached_prefix(models[0], preserved, reveal)
    assert reached_prefix(models[1], preserved, reveal)[0] == frontier
    latest = [latest_arrival(model, end) for model, end in zip(models, deadlines, strict=True)]
    assert set(frontier) == {tuple(row["state"]) for row in parent["rows"]}
    output = []
    for row in parent["rows"]:
        state = tuple(row["state"])
        exact = [window(state) >= reveal for window in latest]
        assert exact == row["exact"]
        if not all(exact):
            continue
        prefix = path_before(predecessors, state)
        tails = [continuation(model, state, reveal, deadline, window)
                 for model, deadline, window in zip(models, deadlines, latest, strict=True)]
        traces = [physical_trace(model, {"path": prefix + tail}) for model, tail in zip(models, tails, strict=True)]
        joined, edges, common = labelled(*traces, 2 * len(prefix))
        standard = {name: [first_fit(trace, case["capacity"], opposed=opposed) for trace in traces]
                    for name, opposed in (("upward", False), ("opposed", True))}
        witness = next((name for name, pair in standard.items()
                        if all(r["status"] == "feasible" for r in pair)), None)
        if witness is not None:
            first, second = [r["addresses"] for r in standard[witness]]
            assert all(first[label] == second[label] for label in common)
            together = dict(status="feasible", rule=witness)
        else:
            together = place_intervals(joined, case["capacity"], 2000, conflicts=edges)
        if together["status"] == "feasible":
            independent = [dict(status="feasible", from_common=True) for _ in traces]
        else:
            independent = [place_intervals(trace, case["capacity"], 2000) for trace in traces]
        output.append(dict(state=state, prefix=prefix, suffixes=tails, independent=independent,
                           together=together, first_fit=standard, common_objects=sorted(common)))
    assert len(output) == parent["summaries"]["exact"]["both"]
    print("checked physical states", case["read_port"], preserved, len(output), flush=True)
    modes = fixed_modes(case, archive, saved_modes)
    return dict(preserved=preserved, reveal=reveal, deadlines=deadlines, capacity=case["capacity"],
                logical_prefixes=len(frontier), tested=output, fixed_modes=modes)


def run(port):
    source = PARENT.read_bytes()
    archived = BOUND.read_bytes()
    inputs = json.loads(decompress(source))["cases"]
    case = next(row for row in inputs if row["read_port"] == port and row["triple_changed"])
    parent = json.loads(decompress(archived))["profiles"][str(port)]
    saved = STATIC.read_bytes()
    saved_modes = json.loads(decompress(saved))[str(port)]["static"]["placement"]
    outcomes = []
    for row in parent:
        outcomes.append(compare(case, row, saved_modes))
        result = outcomes[-1]
        print(port, result["preserved"], len(result["tested"]), result["fixed_modes"]["upper"]["maximum_regret"], flush=True)
    return dict(input_sha256=sha256(source).hexdigest(), bound_sha256=sha256(archived).hexdigest(),
                static_sha256=sha256(saved).hexdigest(), port=port, outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-port", type=int, choices=(32, 128), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.read_port), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
