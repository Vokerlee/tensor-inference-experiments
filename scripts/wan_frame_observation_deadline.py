"""Price information arrival for exact frame placement in the Wan serial cut."""

import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from wan_joint_frame_window import MODES, NamedModel, action_subject, physical_trace, place_intervals
from wan_window_reader_calendar import FRAMES, PORT, RAW_FRAME, graph


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-wan-joint-frame-window/result.json.gz"
INITIAL = (0, 0, 0, 0)


def make_model(case, *, placement=None, sizes=None):
    sizes = case["packed_frame_bytes"] if sizes is None else sizes
    return NamedModel(graph("winograd", atomic=False), case["pitch"], case["capacity"],
                      tuple(sizes), "mixed", case["read_port"], placement=placement)


class GatedPacking(NamedModel):
    """Grant a complete decision only after the indicated frame has landed."""

    def __init__(self, *args, gate, targets, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = gate
        self.targets = targets

    def transitions(self, state, time):
        for move in super().transitions(state, time):
            after, _, name, _, _ = move
            if (name in ("pack", "spill") and state[0] < self.gate
                    and action_subject(state, after, name) in self.targets):
                continue
            yield move


def gate_case(case):
    witness = case["best_triple"]
    if not case["triple_changed"]:
        return None
    layout = tuple(witness["frames"])
    changed = frozenset(case["triple_changed"])
    assert 0 in changed and all(layout[i] in ("pack", "spill") for i in changed)
    first = 0
    args = (graph("winograd", atomic=False), case["pitch"], case["capacity"],
            tuple(case["packed_frame_bytes"]), "mixed", case["read_port"])
    rows = []
    for label, targets in (("first", frozenset((first,))), ("group", changed)):
        for landed in range(1, FRAMES + 1):
            model = GatedPacking(*args, placement=layout, gate=landed, targets=targets)
            row = model.solve()
            if row["feasible"]:
                assert row["finish"] >= witness["finish"]
                assert all(event["start"] >= (landed - 1) * case["pitch"] + RAW_FRAME // PORT for event in row["path"]
                           if event["frame"] in targets and event["name"] in ("pack", "spill"))
                row["addresses"] = place_intervals(physical_trace(model, row), case["capacity"])
            if landed == 1:
                assert row["feasible"] and row["finish"] == witness["finish"]
            rows.append(dict(label=label, landed=landed, **row))
    return dict(source=case["source"], reference=witness["finish"], placement=list(layout), rows=rows)


def placements(model, upper):
    """Map every recorded mode signature to its first achievable completion."""

    initial = INITIAL, 0
    queue = [(0, initial)]
    best = {initial: 0}
    terminal = {}
    while queue:
        tick, key = heapq.heappop(queue)
        if tick != best[key]:
            continue
        state, signature = key
        if state[:2] == (FRAMES, model.complete):
            terminal.setdefault(signature, tick)
            continue
        for after, finish, name, _, _ in model.transitions(state, tick):
            if finish > upper:
                continue
            code = signature
            if name in MODES[1:]:
                code |= MODES.index(name) << (2 * action_subject(state, after, name))
            nxt = after, code
            if finish < best.get(nxt, upper + 1):
                best[nxt] = finish
                heapq.heappush(queue, (finish, nxt))
    return terminal, len(best)


def decode(signature):
    return tuple(MODES[(signature >> (2 * j)) & 3] for j in range(FRAMES))


class DeadlineModel(NamedModel):
    def __init__(self, *args, deadline, **kwargs):
        super().__init__(*args, **kwargs)
        self.deadline = deadline

    def transitions(self, state, time):
        for row in super().transitions(state, time):
            if row[1] <= self.deadline:
                yield row


def common_static(cases):
    # Every feasible shared signature must occur in the anchor input.
    # Enumerate that input once, and certify each anchor signature on
    # the remaining inputs instead of expanding six complete tables.
    anchor = max(range(len(cases)), key=lambda index: sum(cases[index]["packed_frame_bytes"]))
    pivot = cases[anchor]
    signatures, visited = placements(make_model(pivot), pivot["backing"]["finish"])
    assert min(signatures.values()) == pivot["global_mixed"]["finish"]
    scored = []
    queries = 0
    for signature in sorted(signatures):
        layout = decode(signature)
        values = []
        for case in cases:
            model = DeadlineModel(graph("winograd", atomic=False), case["pitch"], case["capacity"],
                                  tuple(case["packed_frame_bytes"]), "mixed", case["read_port"],
                                  deadline=case["backing"]["finish"], placement=layout)
            row = model.solve()
            queries += 1
            if not row["feasible"]:
                break
            values.append(row)
        if len(values) == len(cases):
            times = [row["finish"] for row in values]
            assert times[anchor] == signatures[signature]
            traffic = sum(row["backing_bytes"] for row in values)
            scored.append((max(times), sum(times), traffic, signature, values))
    assert scored
    _, _, _, signature, result = min(scored)
    layout = decode(signature)
    verified = [dict(source=case["source"], addresses=place_intervals(
        physical_trace(make_model(case, placement=layout), row), case["capacity"]), **row)
                for case, row in zip(cases, result, strict=True)]
    return dict(known_static=len(scored), anchor=anchor, enumerated_states=visited,
                anchor_signatures=len(signatures), evaluations=queries, placement=list(layout),
                finishes=[row["finish"] for row in result], cases=verified,
                independent_optimum=[case["global_mixed"]["finish"] for case in cases])


def frontier_before(model, frames):
    """Reachable serial states just before the distinguishing intake."""

    horizon = frames * model.pitch
    best = {INITIAL: 0}
    queue = [(0, INITIAL)]
    frontier = set()
    while queue:
        tick, state = heapq.heappop(queue)
        if tick != best[state]:
            continue
        if state[0] == frames:
            frontier.add(state)
        for after, finish, _, _, _ in model.transitions(state, tick):
            if after[0] > frames or finish > horizon:
                continue
            if finish < best.get(after, horizon + 1):
                best[after] = finish
                heapq.heappush(queue, (finish, after))
    return frontier


def latest_arrival(model, deadline):
    """Backward feasibility on the same finite serial transition graph."""

    @lru_cache(maxsize=None)
    def latest(state):
        if state[:2] == (FRAMES, model.complete):
            return deadline
        admitted = state[0]
        ready = 0 if admitted == 0 else (admitted - 1) * model.pitch + RAW_FRAME // PORT
        cut = admitted * model.pitch if admitted < FRAMES else deadline
        feasible_start = -1
        for after, finish, name, _, _ in model.transitions(state, ready):
            if finish > deadline:
                continue
            bound = latest(after)
            if bound < finish:
                continue
            if name.startswith("arrive"):
                can_start = cut
            else:
                duration = finish - ready
                can_start = min(bound, cut) - duration
            assert can_start >= ready
            feasible_start = max(feasible_start, can_start)
        return feasible_start

    return latest


def paired_regret(worlds, frames):
    reveal = frames * worlds[0].pitch
    assert worlds[0].packed_sizes[:frames] == worlds[1].packed_sizes[:frames]
    optimum = [world.solve()["finish"] for world in worlds]
    frontier = sorted(frontier_before(worlds[0], frames))
    assert set(frontier) == frontier_before(worlds[1], frames)

    def common(extra):
        deadlines = [x+extra for x in optimum]
        windows = [latest_arrival(world, limit) for world, limit in zip(worlds, deadlines, strict=True)]
        return [state for state in frontier if all(window(state) >= reveal for window in windows)]

    ideal = common(0)
    if ideal:
        best = dict(state=ideal[0], excess=0)
    else:
        ceiling = 2 * worlds[0].pitch
        best = None
        low, high = 1, ceiling
        while low <= high:
            limit = (low + high) // 2
            possible = common(limit)
            if possible:
                best = dict(state=possible[0], excess=limit)
                high = limit - 1
            else:
                low = limit + 1
    return dict(reveal=reveal, equal_frames=frames, states=len(frontier), both_optimum=len(ideal),
                optimum=optimum, best=best)


def stress(cases):
    good = next(row for row in cases if row["triple_changed"])
    weak = next(row for row in cases if not row["triple_changed"])
    early = list(good["packed_frame_bytes"])
    results = []
    for count in (1, 2, 3):
        changed = early[:count] + weak["packed_frame_bytes"][count:]
        worlds = [make_model(good), make_model(good, sizes=changed)]
        results.append(dict(original=early, replaced=changed, **paired_regret(worlds, count)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-port", type=int, required=True, choices=(32, 128))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = gzip.decompress(PARENT.read_bytes())
    all_cases = json.loads(prior)["cases"]
    cases = [row for row in all_cases if row["read_port"] == args.read_port]
    gated = [r for case in cases if (r := gate_case(case)) is not None]
    for g in gated:
        print("gate", g["source"], [(row["label"], row["landed"], row.get("finish"))
                                    for row in g["rows"]], flush=True)
    static = common_static(cases)
    print("static", static["placement"], static["known_static"], static["finishes"], static["independent_optimum"],
          flush=True)
    prefix = stress(cases)
    print("prefix", [(case["equal_frames"], case["optimum"], case["both_optimum"], case["best"])
                    for case in prefix], flush=True)
    output = dict(sha256=sha256(prior).hexdigest(), read_port=args.read_port, gates=gated,
                  static=static, synthetic_prefix=prefix)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
