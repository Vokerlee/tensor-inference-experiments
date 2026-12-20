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


def layout_ok(model, after, required, name, frame):
    if name in MODES[1:]:
        return MODES[(required >> (2 * frame)) & 3] == name
    if name == "arrive":
        return MODES[(required >> (2 * frame)) & 3] != "arrive-backed"
    if name in ("part", "part-backed"):
        return (MODES[(required >> (2 * frame)) & 3] == "arrive-backed") == (name == "part-backed")
    (admitted, done, packed, backed), _, _, signature = after
    for frame in model.jobs[model.job_index[name]].frames:
        if frame < admitted and not model.readers[frame] & ~done:
            if ((required ^ signature) >> (2 * frame)) & 3:
                return False
    return True


def solve(model, mode, limit, required=None):
    # The full-frontier pass stores one compact integer per search state.
    # Predecessors are needed only when reconstructing a selected signature.
    frame_bits = (1 << FRAMES) - 1
    done_bits = model.complete
    done_width = len(model.jobs)

    def number(key):
        (admitted, done, packed, backed), part, external, signature = key
        storage = (packed << FRAMES) | backed
        arrival = (admitted << 3) | (part << 1) | external
        history = (signature << (2 * FRAMES)) | storage
        return (((history << done_width) | done) << 6) | arrival

    def state(code):
        arrival = code & 63
        admitted, part, external = arrival >> 3, (arrival >> 1) & 3, bool(arrival & 1)
        body = code >> 6
        done, history = body & done_bits, body >> done_width
        backed, packed = history & frame_bits, (history >> FRAMES) & frame_bits
        return (admitted, done, packed, backed), part, external, history >> (2 * FRAMES)

    initial = number((INITIAL, 0, False, 0))
    times = {initial: 0}
    history = {} if required is not None else None
    queue = [(0, initial)]
    terminals = {}
    while queue:
        tick, code = heapq.heappop(queue)
        if tick != times[code]:
            continue
        key = state(code)
        if key[0][:2] == (FRAMES, model.complete):
            terminals.setdefault(key[3], tick)
            if required is not None:
                assert key[3] == required
                path = []
                while code != initial:
                    code, event = history[code]
                    path.append(event)
                path.reverse()
                records = [row for row in path if row["name"] in ("part", "part-backed")
                           or row["frame"] == FRAME and row["name"].startswith("arrive")]
                if mode != "burst":
                    assert [row["start"] for row in records] == [
                        FRAME * model.pitch + i * SEPARATION for i in range(PARTS)]
                return dict(finish=tick, frames=decode(required), path=path,
                            backing_bytes=sum(row["backing"] for row in path),
                            peak=max(row["peak"] for row in path))
            continue
        for after, start, finish, name, frame, peak, backing in transitions(model, key, tick, mode):
            assert start >= tick and peak <= model.capacity
            if finish > limit or required is not None and not layout_ok(model, after, required, name, frame):
                continue
            next_code = number(after)
            if finish < times.get(next_code, limit + 1):
                times[next_code] = finish
                if history is not None:
                    history[next_code] = code, dict(start=start, finish=finish, name=name,
                                                    frame=frame, peak=peak, backing=backing)
                heapq.heappush(queue, (finish, next_code))
    assert required is None
    return terminals, len(times)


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


def evaluate(case, archive, modes):
    models = [make_model(case, sizes=archive[k]) for k in ("original", "replaced")]
    deadlines = archive["optimum"]
    assert [row.solve()["finish"] for row in models] == deadlines
    result = {}
    for mode in modes:
        ceiling = max(deadlines) + models[0].pitch
        tables, states = zip(*(solve(model, mode, ceiling) for model in models), strict=True)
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
            outcomes = [solve(model, mode, table[code], required=code)
                        for model, table in zip(models, tables, strict=True)]
            assert [row["finish"] for row in outcomes] == [table[code] for table in tables]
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
    if "burst" in result:
        assert result["burst"]["optimum"] == deadlines
    if "staged" in result and "reserved" in result:
        assert result["staged"]["objective"] <= result["reserved"]["objective"]
    return dict(deadlines=deadlines, modes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-port", type=int, required=True, choices=(32, 128))
    parser.add_argument("--mode", choices=MODES_INTAKE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, control = PARENT.read_bytes(), DEADLINES.read_bytes()
    cases = json.loads(gzip.decompress(source))["cases"]
    case = next(row for row in cases if row["read_port"] == args.read_port and row["triple_changed"])
    comparison = json.loads(gzip.decompress(control))[str(args.read_port)]["synthetic_prefix"]
    archive = next(row for row in comparison if row["equal_frames"] == FRAME)
    modes = (args.mode,) if args.mode else MODES_INTAKE
    evidence = evaluate(case, archive, modes)
    args.output.write_text(json.dumps(dict(parent=sha256(source).hexdigest(),
                                           control=sha256(control).hexdigest(),
                                           read_port=args.read_port, **evidence)) + "\n")


if __name__ == "__main__":
    main()
