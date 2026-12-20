"""Price staged allocation of a fourth Wan frame under two suffix deadlines."""

import argparse
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from compare_wan_prefix_work_bound import DEADLINES
from wan_frame_observation_deadline import INITIAL, PARENT, decode, make_model
from wan_joint_frame_window import MODES, action_subject, physical_trace, place_intervals
from wan_subframe_last_read import CHUNK, INPUT_PORT, PARTS
from wan_window_reader_calendar import FRAMES, RAW_FRAME


FRAME = 3
SEPARATION = 128
MODES_INTAKE = ("burst", "reserved", "staged")


def transitions(model, key, time, mode):
    state, part, external, signature = key
    admitted, done, packed, backed = state
    if mode == "burst" or admitted != FRAME:
        assert part == 0 and not external
        for after, finish, name, peak, backing in model.transitions(state, time):
            subject = action_subject(state, after, name)
            start = subject * model.pitch if name.startswith("arrive") else time
            code = signature
            if name in MODES[1:]:
                code |= MODES.index(name) << (2 * subject)
            yield (after, 0, False, code), start, finish, name, subject, peak, backing
        return

    start = FRAME * model.pitch + part * SEPARATION
    finish = start + CHUNK // INPUT_PORT
    live = model.live(state)
    reserved = RAW_FRAME if mode == "reserved" and part else part * CHUNK
    if external:
        reserved = 0

    # Between mandatory portions, only already-admitted frames can be read.
    for after, end, name, peak, backing in model.dispatches(state, time, start, live + reserved):
        subject = action_subject(state, after, name)
        code = signature
        if name in MODES[1:]:
            code |= MODES.index(name) << (2 * subject)
        yield (after, part, external, code), time, end, name, subject, peak, backing

    for backing in ((external,) if part else (False, True)):
        future_reserve = 0 if backing else RAW_FRAME if mode == "reserved" else (part + 1) * CHUNK
        peak = live + future_reserve
        if peak > model.capacity:
            continue
        if part < PARTS - 1:
            after = (state, part + 1, backing, signature)
            name = "part-backed" if backing else "part"
        else:
            code = signature | (MODES.index("arrive-backed") << (2 * FRAME) if backing else 0)
            after = ((admitted + 1, done, packed, backed | ((1 << FRAME) if backing else 0)), 0, False, code)
            name = "arrive-backed" if backing else "arrive"
        yield after, start, finish, name, FRAME, peak, CHUNK if backing else 0


def solve(model, mode, limit):
    initial = (INITIAL, 0, False, 0)
    times = {initial: 0}
    history = {}
    queue = [(0, initial)]
    terminals = {}
    while queue:
        tick, key = heapq.heappop(queue)
        if tick != times[key]:
            continue
        if key[0][:2] == (FRAMES, model.complete):
            terminals.setdefault(key[3], key)
            continue
        for after, start, finish, name, frame, peak, backing in transitions(model, key, tick, mode):
            assert start >= tick and peak <= model.capacity
            if finish <= limit and finish < times.get(after, limit + 1):
                times[after] = finish
                history[after] = key, dict(start=start, finish=finish, name=name,
                                           frame=frame, peak=peak, backing=backing)
                heapq.heappush(queue, (finish, after))

    def witness(signature):
        cursor = terminals[signature]
        path = []
        while cursor != initial:
            cursor, event = history[cursor]
            path.append(event)
        path.reverse()
        records = [row for row in path if row["name"] in ("part", "part-backed")
                   or row["frame"] == FRAME and row["name"].startswith("arrive")]
        if mode != "burst":
            assert [row["start"] for row in records] == [
                FRAME * model.pitch + i * SEPARATION for i in range(PARTS)]
        return dict(finish=path[-1]["finish"], frames=decode(signature), path=path,
                    backing_bytes=sum(row["backing"] for row in path),
                    peak=max(row["peak"] for row in path))

    return {code: times[key] for code, key in terminals.items()}, witness, len(times)


def addresses(model, mode, witness):
    rows = witness["path"]
    parts = None
    if mode != "burst":
        indices = [i for i, row in enumerate(rows)
                   if row["frame"] == FRAME and row["name"] in ("part", "arrive")]
        # In a raw route there are two portion records and one final arrival.
        if indices:
            assert len(indices) == PARTS
            parts = {FRAME: [(2 * indices[0], RAW_FRAME)] if mode == "reserved" else
                     [(2 * i, CHUNK) for i in indices]}
    physical = physical_trace(model, witness, intake_parts=parts)
    return place_intervals(physical, model.capacity)


def evaluate(case, archive):
    models = [make_model(case, sizes=archive[k]) for k in ("original", "replaced")]
    deadlines = archive["optimum"]
    assert [row.solve()["finish"] for row in models] == deadlines
    result = {}
    for mode in MODES_INTAKE:
        ceiling = max(deadlines) + models[0].pitch
        tables, witnesses, states = zip(*(solve(model, mode, ceiling) for model in models), strict=True)
        shared = set(tables[0]) & set(tables[1])
        assert shared
        optimal = [min(table.values()) for table in tables]

        def rank(code):
            times = [table[code] for table in tables]
            delays = [t - d for t, d in zip(times, deadlines, strict=True)]
            return max(delays), sum(delays), code

        order = sorted(shared, key=rank)
        logical = order[0]
        assert max(deadlines) + rank(logical)[0] <= ceiling
        verified = None
        tested = []
        for code in order[:12]:
            outcomes = [w(code) for w in witnesses]
            status = [addresses(m, mode, row) for m, row in zip(models, outcomes, strict=True)]
            tested.append(dict(layout=decode(code), finish=[row["finish"] for row in outcomes],
                               status=[row["status"] for row in status]))
            if all(row["status"] == "feasible" for row in status):
                verified = dict(outcomes=outcomes, addresses=status)
                break
        result[mode] = dict(optimum=optimal, layouts=len(shared), states=states,
                            logical=[table[logical] for table in tables], objective=rank(logical)[:2], verified=verified,
                            tried=tested)
        print(case["read_port"], mode, "optimum", optimal, "static", result[mode]["logical"],
              "addresses", tested[-1], flush=True)
    assert result["burst"]["optimum"] == deadlines
    assert result["staged"]["objective"] <= result["reserved"]["objective"]
    return dict(deadlines=deadlines, modes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-port", type=int, required=True, choices=(32, 128))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, control = PARENT.read_bytes(), DEADLINES.read_bytes()
    cases = json.loads(gzip.decompress(source))["cases"]
    case = next(row for row in cases if row["read_port"] == args.read_port and row["triple_changed"])
    comparison = json.loads(gzip.decompress(control))[str(args.read_port)]["synthetic_prefix"]
    archive = next(row for row in comparison if row["equal_frames"] == FRAME)
    evidence = evaluate(case, archive)
    args.output.write_text(json.dumps(dict(parent=sha256(source).hexdigest(),
                                           control=sha256(control).hexdigest(),
                                           read_port=args.read_port, **evidence)) + "\n")


if __name__ == "__main__":
    main()
