"""Compare a compulsory-work prefix screen with exact Wan suffix search."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from wan_frame_observation_deadline import PARENT, frontier_before, latest_arrival, make_model
from wan_window_reader_calendar import FRAMES, PORT, RAW_FRAME


DEADLINES = PARENT.parent.parent / "2026-12-20-wan-frame-observation-deadline/deadlines.json.gz"


def graph_releases(model):
    releases = []
    for job in model.jobs:
        releases.append(max((job.released, *(releases[parent] for parent in job.parents))))
    return releases


def frame_work(model, state, frame, reads, may_pack_earlier):
    if not reads:
        return 0
    _, _, packed, backed = state
    raw_read = RAW_FRAME // model.read_port
    if backed & (1 << frame):
        return reads * (raw_read + RAW_FRAME // PORT)
    size = model.packed_sizes[frame]
    packed_read = (size + model.read_port - 1) // model.read_port + 9
    if packed & (1 << frame):
        return reads * packed_read
    setup = 0 if may_pack_earlier else raw_read + size // PORT + 9
    return min(reads * raw_read, setup + reads * packed_read)


def work_completion(model, state, windows, *, forced_backing=False):
    """Lower bound by work still compulsory at one or more intake cuts."""
    admitted, done, _, _ = state
    all_releases = graph_releases(model)
    if forced_backing:
        assert admitted < FRAMES
        if model.live(state) + RAW_FRAME > model.capacity:
            landed, done, packed, backed = state
            state = (landed, done, packed, backed | (1 << landed))
    best = None
    for anchor in range(admitted, FRAMES + 1 if windows else admitted + 1):
        if anchor == admitted:
            time = admitted * model.pitch
            # This cut precedes the next landing and includes all undone work.
            minimum_release = 0
            free_pack_before = 0
        else:
            time = (anchor - 1) * model.pitch + RAW_FRAME // PORT
            # A job depending on the new frame cannot run until it lands.
            minimum_release = anchor
            free_pack_before = anchor - 1
        pending = [job for i, job in enumerate(model.jobs)
                   if not done & (1 << i) and all_releases[i] >= minimum_release]
        matrix_vector = sum(job.math_ticks for job in pending)
        reads = [sum(frame in job.frames for job in pending) for frame in range(FRAMES)]
        transfer = sum(frame_work(model, state, frame, reads[frame], frame < free_pack_before)
                       for frame in range(FRAMES))
        landings = (FRAMES - anchor) * (RAW_FRAME // PORT)
        candidate = dict(cut=anchor, bound=time + matrix_vector + transfer + landings,
                         math=matrix_vector, transfer=transfer, landing=landings)
        if best is None or candidate["bound"] > best["bound"]:
            best = candidate
    return best


def evaluate(case, archive):
    preserved = archive["equal_frames"]
    models = [make_model(case, sizes=archive[key]) for key in ("original", "replaced")]
    reveal = archive["reveal"]
    deadlines = archive["optimum"]
    controls = [model.solve() for model in models]
    assert [row["finish"] for row in controls] == deadlines
    frontier = sorted(frontier_before(models[0], preserved))
    assert set(frontier) == frontier_before(models[1], preserved)
    assert len(frontier) == archive["states"]

    exact = [latest_arrival(model, end) for model, end in zip(models, deadlines, strict=True)]
    rows = []
    for state in frontier:
        aggregate = [work_completion(model, state, False) for model in models]
        windows = [work_completion(model, state, True) for model in models]
        arrival = [work_completion(model, state, True, forced_backing=True) for model in models]
        assert all(a["bound"] <= w["bound"] <= b["bound"]
                   for a, w, b in zip(aggregate, windows, arrival, strict=True))
        viable = [check(state) >= reveal for check in exact]
        assert all(not yes or w["bound"] <= end
                   for yes, w, end in zip(viable, arrival, deadlines, strict=True))
        rows.append(dict(state=state, aggregate=aggregate, windows=windows, arrival=arrival, exact=viable))

    def counts(name):
        memberships = [[p["bound"] <= end for p, end in zip(row[name], deadlines, strict=True)]
                       if name != "exact" else row["exact"] for row in rows]
        return dict(each=[sum(row[i] for row in memberships) for i in range(len(models))],
                    both=sum(all(row) for row in memberships))

    summaries = {name: counts(name) for name in ("aggregate", "windows", "arrival", "exact")}
    assert summaries["exact"]["both"] == archive["both_optimum"]
    print(case["read_port"], preserved, deadlines, len(frontier), summaries, flush=True)
    return dict(preserved=preserved, reveal=reveal, deadlines=deadlines, archive=archive,
                summaries=summaries, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = PARENT.read_bytes()
    archived = DEADLINES.read_bytes()
    cases = json.loads(gzip.decompress(source))["cases"]
    profiles = json.loads(gzip.decompress(archived))
    result = {}
    for port in (32, 128):
        case = next(row for row in cases if row["read_port"] == port and row["triple_changed"])
        result[port] = [evaluate(case, row) for row in profiles[str(port)]["synthetic_prefix"]]
    args.output.write_text(json.dumps(dict(input=sha256(source).hexdigest(),
                                           archive=sha256(archived).hexdigest(),
                                           profiles=result), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
