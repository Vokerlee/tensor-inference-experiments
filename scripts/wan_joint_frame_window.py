"""Audit coupled exact frame placements on overlapping temporal convolution windows."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

from wan_window_reader_calendar import FRAMES, RAW_FRAME, SCRATCH, Model, graph


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-wan-window-reader-calendar/evidence.zip"
MODES = ("raw", "pack", "spill", "arrive-backed")
CASES = ((128, 640, 12 * 1024), (32, 640, 16 * 1024))


def changed_component(old, new):
    change = old ^ new
    assert change and change.bit_count() == 1
    return change.bit_length() - 1


def action_subject(before, after, name):
    if name.startswith("arrive"):
        return before[0]
    if name == "pack":
        return changed_component(before[2], after[2])
    if name == "spill":
        return changed_component(before[3], after[3])
    return None


class NamedModel(Model):
    """Reuse the exact serial state search and keep frame identities at each step."""

    def __init__(self, *args, placement=None):
        super().__init__(*args)
        self.placement = placement
        self.job_index = {job.name: i for i, job in enumerate(self.jobs)}

    def transitions(self, state, time):
        for move in super().transitions(state, time):
            if self.placement is None:
                yield move
                continue
            after, _, name, _, _ = move
            frame = action_subject(state, after, name)
            if frame is not None:
                mode = self.placement[frame]
                if name == "arrive" and mode != "arrive-backed" or name == mode:
                    yield move
                continue
            job = self.jobs[self.job_index[name]]
            final = [f for f in job.frames if not self.readers[f] & ~after[1]]
            if all(self.placement[f] != "pack" or state[2] & (1 << f) for f in final) and all(
                self.placement[f] != "spill" or state[3] & (1 << f) for f in final
            ):
                yield move

    def audit(self, initial, state, predecessors, finish, states):
        outcome = super().audit(initial, state, predecessors, finish, states)
        path = []
        cursor = state
        while cursor != initial:
            before, start, end, name, peak, backing = predecessors[cursor]
            frame = action_subject(before, cursor, name)
            experiment_start = frame * self.pitch if name.startswith("arrive") else start
            assert experiment_start >= start
            path.append(dict(start=experiment_start, finish=end, name=name,
                             frame=frame, peak=peak, backing=backing))
            cursor = before
        path.reverse()
        placement = ["raw"] * FRAMES
        for event in path:
            if event["name"] in ("pack", "spill", "arrive-backed"):
                placement[event["frame"]] = event["name"]
        if self.placement is not None:
            assert tuple(placement) == self.placement
        return dict(**outcome, path=path, frames=placement)


def match(model, archived):
    result = model.solve()
    for key in ("feasible", "finish", "states", "peak", "backing_bytes", "calendar"):
        if key in archived:
            assert json.dumps(result[key]) == json.dumps(archived[key]), key
    return result


@dataclass
class Lifetime:
    label: str
    start: int
    end: int | None
    size: int
    step: int


def physical_trace(model, outcome, intake_parts=None, *, complete=True):
    """Replay last readers and local aliasing before contiguous assignment."""

    objects = []
    active = {}
    done = 0

    def allocate(key, start, size, alignment):
        active[key] = len(objects)
        objects.append(Lifetime(str(key), start, None, size, alignment))

    def retire(key, end):
        objects[active.pop(key)].end = end

    for at, row in enumerate(outcome["path"]):
        start, stop = 2 * at, 2 * at + 1
        name, frame = row["name"], row["frame"]
        if name == "arrive":
            allocate(("raw", frame), start, RAW_FRAME, 512)
        elif name == "pack":
            allocate(("packed", frame), start, model.packed_sizes[frame], 32)
            retire(("raw", frame), stop)
        elif name == "spill":
            retire(("raw", frame), stop)
        elif name not in ("arrive-backed", "part", "part-backed"):
            index = model.job_index[name]
            job = model.jobs[index]
            done |= 1 << index
            alias = next((p for p in job.parents if p in active and
                          not model.dependents[p] & ~done and
                          model.jobs[p].bytes_out >= job.bytes_out), None)
            if job.bytes_out:
                if alias is None:
                    allocate(index, start, job.bytes_out, 512)
                else:
                    active[index] = active.pop(alias)
            for parent in job.parents:
                if parent in active and not model.dependents[parent] & ~done:
                    retire(parent, stop)
            for src in job.frames:
                if not model.readers[src] & ~done:
                    key = ("raw", src) if ("raw", src) in active else ("packed", src)
                    if key in active:
                        retire(key, stop)
    if complete:
        assert not active
    else:
        for key in tuple(active):
            retire(key, 2 * len(outcome["path"]))
    assert all(x.end is not None for x in objects)
    if intake_parts:
        for frame, parts in intake_parts.items():
            label = str(("raw", frame))
            allocation = next((entry for entry in objects if entry.label == label), None)
            if allocation is None:
                continue
            assert sum(size for _, size in parts) == allocation.size
            assert all(event <= allocation.start < allocation.end for event, _ in parts)
            objects.remove(allocation)
            objects.extend(Lifetime(str(("raw", frame, part)), start, allocation.end, size, allocation.step)
                           for part, (start, size) in enumerate(parts))
    return objects


def place_intervals(trace, capacity, limit=120_000, *, fixed=None, conflicts=None):
    fixed = {} if fixed is None else fixed
    overlaps = [set() for _ in trace]
    domains = []
    for i, a in enumerate(trace):
        base = (SCRATCH + a.step - 1) // a.step * a.step
        legal = range(base, capacity - a.size + 1, a.step)
        if a.label in fixed:
            address = fixed[a.label]
            if address not in legal:
                return dict(status="infeasible", visited=0)
            domains.append((address,))
        else:
            domains.append(tuple(legal))
        for j, b in enumerate(trace[:i]):
            clash = a.start < b.end and b.start < a.end if conflicts is None else (j, i) in conflicts
            if clash:
                overlaps[i].add(j)
                overlaps[j].add(i)
    visited = 0

    def recurse(options, offsets):
        nonlocal visited
        if not options:
            return offsets
        if visited >= limit:
            return None
        visited += 1
        i = min(options, key=lambda x: (len(options[x]), -len(overlaps[x]), x))
        for offset in options[i]:
            rest = {j: d for j, d in options.items() if j != i}
            for j in overlaps[i] & rest.keys():
                rest[j] = tuple(x for x in rest[j] if x + trace[j].size <= offset
                                or offset + trace[i].size <= x)
                if not rest[j]:
                    break
            else:
                found = recurse(rest, {**offsets, i: offset})
                if found is not None:
                    return found
            if visited >= limit:
                break
        return None

    offsets = recurse(dict(enumerate(domains)), {})
    if offsets is None:
        return dict(status="unresolved" if visited >= limit else "infeasible", visited=visited)

    intervals = []
    for i, a in enumerate(trace):
        start = offsets[i]
        assert start % a.step == 0 and SCRATCH <= start <= capacity - a.size
        assert all(offsets[j] + trace[j].size <= start or start + a.size <= offsets[j] for j in overlaps[i])
        intervals.append(dict(buffer=a.label, alloc_event=a.start, release_event=a.end,
                              address=start, bytes=a.size, alignment=a.step))
    return dict(status="feasible", visited=visited, intervals=intervals)


def window_features(model, outcome):
    starts = [event["finish"] for event in outcome["path"] if event["name"].startswith("arrive")]
    end = [0] * FRAMES
    for event in outcome["path"]:
        index = model.job_index.get(event["name"])
        if index is not None:
            for frame in model.jobs[index].frames:
                end[frame] = event["finish"]
    windows = list(zip(starts, end, strict=True))
    arrivals = [frame * model.pitch for frame in range(FRAMES)]
    pairs = []
    for a, b in combinations(range(FRAMES), 2):
        earliest = max(starts[a], starts[b])
        latest = min(end[a], end[b])
        pairs.append(dict(frames=[a,b], overlap=earliest < latest,
                          same_intake=any(earliest <= t < latest for t in arrivals),
                          shared_reader=bool(model.readers[a] & model.readers[b])))
    return dict(windows=windows, pairs=pairs)


def score(row):
    if not row["feasible"]:
        return float("inf"), float("inf"), float("inf")
    return row["finish"], row["backing_bytes"], row["peak"]


def exact_neighborhood(seed, count, evaluate, groups=None):
    options = []
    for positions in combinations(range(FRAMES), count) if groups is None else groups:
        alternatives = [[mode for mode in MODES if mode != seed[i]] for i in positions]
        for modes in product(*alternatives):
            trial = list(seed)
            for i, mode in zip(positions, modes, strict=True):
                trial[i] = mode
            row = evaluate(tuple(trial))
            options.append(dict(frames=list(positions), modes=list(modes), placement=trial,
                                feasible=row["feasible"], finish=row.get("finish"), peak=row.get("peak"),
                                backing=row.get("backing_bytes")))
    return options


def connected_triples(pairs, *, use):
    edges = {tuple(p["frames"]) for p in pairs if any(p[name] for name in use)}
    return [triple for triple in combinations(range(FRAMES), 3)
            if sum(edge in edges for edge in combinations(triple, 2)) >= 2]


def compare(archive, reference, *, triples):
    args = (graph("winograd", atomic=False), archive["pitch"], archive["capacity"],
            tuple(archive["packed_frame_bytes"]))
    def model(policy, *, placement=None):
        return NamedModel(*args, policy, archive["read_port"], placement=placement)

    backing = match(model("backing"), reference)
    unconstrained = match(model("mixed"), archive)
    cached = {}

    def evaluate(placement):
        if placement not in cached:
            m = model("mixed", placement=placement)
            cached[placement] = m.solve()
        return cached[placement]

    current = tuple(backing["frames"])
    assert score(evaluate(current))[:1] == score(backing)[:1]
    descending = []
    while True:
        singles = exact_neighborhood(current, 1, evaluate)
        best = min((tuple(row["placement"]) for row in singles), key=lambda p: score(evaluate(p)))
        if score(evaluate(best)) >= score(evaluate(current)):
            break
        current = best
        descending.append(list(current))
    hold = evaluate(current)
    start_windows = window_features(model("mixed"), hold)
    pair_cases = exact_neighborhood(current, 2, evaluate)
    best = min((tuple(row["placement"]) for row in pair_cases), key=lambda p: score(evaluate(p)))
    pair_best = evaluate(best)
    if score(pair_best) >= score(hold):
        pair_best = hold
    improved = [row for row in pair_cases
                if score(evaluate(tuple(row["placement"]))) < score(hold)]
    triplets = {key: connected_triples(start_windows["pairs"], use=features)
                for key, features in (
                    ("reader", ("shared_reader",)), ("intake", ("same_intake",)),
                    ("union", ("shared_reader", "same_intake")),
                )}
    trial_triples = exact_neighborhood(current, 3, evaluate, triplets["union"]) if triples else []
    triple_best = hold
    if trial_triples:
        selected = min((tuple(row["placement"]) for row in trial_triples), key=lambda p: score(evaluate(p)))
        if score(evaluate(selected)) < score(triple_best):
            triple_best = evaluate(selected)
    best_changed = [i for i in range(FRAMES) if hold["frames"][i] != triple_best["frames"][i]]
    footprints = {}
    for key, row in (("backing", backing), ("single", hold), ("pair", pair_best),
                     ("triple", triple_best), ("global", unconstrained)):
        footprints[key] = place_intervals(physical_trace(model("mixed"), row), archive["capacity"])
    assert all(row["finish"] >= unconstrained["finish"] for row in (hold, pair_best))
    return dict(source=archive["source"], packed_frame_bytes=archive["packed_frame_bytes"],
                read_port=archive["read_port"], pitch=archive["pitch"], capacity=archive["capacity"],
                windows=start_windows, descent=descending, backing=backing, singles=hold,
                best_pair=pair_best, global_mixed=unconstrained,
                all_singles=singles, all_pairs=pair_cases, improving_pairs=improved,
                triple_groups=triplets, triple_choices=trial_triples, best_triple=triple_best,
                triple_changed=best_changed,
                physical=footprints, evaluated=len(cached))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--read-port", type=int, choices=(32, 128))
    parser.add_argument("--triples", action="store_true")
    args = parser.parse_args()
    blob = PARENT.read_bytes()
    with ZipFile(PARENT) as archive:
        rows = json.loads(archive.read("result.json"))["cases"]
    outcomes = []
    for read, pitch, capacity in CASES:
        if args.read_port is not None and read != args.read_port:
            continue
        matched = [row for row in rows if row["route"] == "winograd"
                   and (row["read_port"], row["pitch"], row["capacity"]) == (read, pitch, capacity)]
        backing, = (row for row in matched if row["policy"] == "backing")
        for entry in (row for row in matched if row["policy"] == "mixed"):
            case = compare(entry, backing, triples=args.triples)
            outcomes.append(case)
            print(read, pitch, capacity, case["source"],
                  [(key, case[key]["finish"], case[key]["peak"], case["physical"][physical]["status"])
                   for key, physical in (("backing", "backing"), ("singles", "single"),
                                         ("best_pair", "pair"), ("best_triple", "triple"), ("global_mixed", "global"))],
                  len(case["improving_pairs"]), flush=True)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    output = dict(archive_sha256=sha256(blob).hexdigest(), cases=outcomes)
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
