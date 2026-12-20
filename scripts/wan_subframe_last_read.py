"""Pay for partial contractions when the Wan producer admits part of a frame."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import heapq
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from replay_wan_retained_packets import cases
from wan_window_reader_calendar import FRAMES, RAW_FRAME, SCRATCH, VECTOR, graph


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-wan-window-reader-calendar/evidence.zip"
PARTS = 3
CHUNK = RAW_FRAME // PARTS
INPUT_PORT = 32
RESULT_PORT = 256
RHS_RATE = 256
RHS_BLOCK = 32 * 1024
K_ISSUES_PER_PART = 6


@dataclass(frozen=True)
class Scenario:
    pitch: int
    separation: int
    capacity: int
    read: int


def arrivals(scenario):
    return tuple(i * scenario.pitch + j * scenario.separation
                 for i in range(FRAMES) for j in range(PARTS))


class Model:
    """Serial intake and compute with frozen arithmetic across frame chunks."""

    def __init__(self, route, scenario, split, feedback=True, programming=False):
        self.route = route
        self.jobs = graph(route, atomic=False)
        self.scenario = scenario
        self.split = split
        self.feedback = feedback
        self.programming = programming
        self.arrivals = arrivals(scenario)
        assert all(b - a >= CHUNK // INPUT_PORT for a, b in zip(self.arrivals, self.arrivals[1:]))
        self.sizes = tuple(PARTS if job.frames else 1 for job in self.jobs)
        self.readers = tuple(
            tuple(i for i, job in enumerate(self.jobs) if frame in job.frames) for frame in range(FRAMES))
        self.children = tuple(
            tuple(j for j, job in enumerate(self.jobs) if i in job.parents) for i in range(len(self.jobs)))

    def source_live(self, admitted, done):
        return sum(CHUNK for src in range(admitted)
                   if any(done[i] <= src % PARTS for i in self.readers[src // PARTS]))

    def source_read_ticks(self, job, begin, end):
        return (end - begin) * len(job.frames) * CHUNK // self.scenario.read

    def intake(self, admitted, done, live):
        return self.arrivals[admitted] + CHUNK // INPUT_PORT, live + CHUNK

    @lru_cache(maxsize=131072)
    def live(self, admitted, done):
        raw = self.source_live(admitted, done)
        written = sum(job.bytes_out for i, job in enumerate(self.jobs)
                      if done[i] and any(not done[j] for j in self.children[i]))
        return SCRATCH + raw + written

    def choices(self, state, time, *, dispatch_only=False):
        admitted, done = state
        live = self.live(admitted, done)
        deadline = self.arrivals[admitted] if admitted < len(self.arrivals) else float("inf")
        if dispatch_only:
            deadline = float("inf")
        elif admitted < len(self.arrivals):
            end, peak = self.intake(admitted, done, live)
            next_intake = self.arrivals[admitted + 1] if admitted + 1 < len(self.arrivals) else float("inf")
            if peak <= self.scenario.capacity and end <= next_intake:
                yield (admitted + 1, done), end, None, peak, 0, 0
        for i, job in enumerate(self.jobs):
            begin = done[i]
            length = self.sizes[i]
            if begin == length or any(done[j] != self.sizes[j] for j in job.parents):
                continue
            if job.frames:
                # The last-arriving frame determines which equal-index
                # portions are ready. Earlier frames are never delayed
                # past the next frame's first intake in these profiles.
                ready = max(0, min(PARTS, admitted - max(job.frames) * PARTS))
            else:
                ready = 1
            stops = range(begin + 1, ready + 1) if self.split else (length,) if ready == length else ()
            for end in stops:
                reuse = not begin and any(
                    self.jobs[parent].bytes_out >= job.bytes_out and
                    all(j == i or done[j] for j in self.children[parent])
                    for parent in job.parents
                )
                peak = live + (job.bytes_out if not begin and not reuse else 0)
                if peak > self.scenario.capacity:
                    continue
                count = end - begin
                math = job.math_ticks * count // length
                program_blocks = K_ISSUES_PER_PART * count if job.frames else 0
                source_ticks = self.source_read_ticks(job, begin, end)
                feedback_bytes = 0
                if self.feedback:
                    # Materialize a result after each explicit dispatch.
                    # A merged contiguous dispatch keeps its recurrence in
                    # the current accumulator and pays no intermediate store.
                    feedback_bytes = job.bytes_out + (job.bytes_out if begin else 0)
                    feedback_bytes += sum(self.jobs[parent].bytes_out for parent in job.parents) if not begin else 0
                service = math + source_ticks + feedback_bytes // RESULT_PORT
                if self.programming:
                    service += program_blocks * RHS_BLOCK // RHS_RATE
                if time + service > deadline:
                    continue
                after = done[:i] + (end,) + done[i + 1:]
                yield (admitted, after), time + service, (i, begin, end), peak, feedback_bytes, program_blocks

    def solve(self):
        initial = (0, (0,) * len(self.jobs))
        end = (len(self.arrivals), self.sizes)
        times = {initial: 0}
        predecessors = {}
        frontier = [(0, initial)]
        while frontier:
            time, state = heapq.heappop(frontier)
            if times[state] != time:
                continue
            if state == end:
                return self.audit(initial, end, predecessors, times, len(times))
            for after, finish, action, peak, feedback, blocks in self.choices(state, time):
                if finish >= times.get(after, float("inf")):
                    continue
                times[after] = finish
                predecessors[after] = state, time, finish, action, peak, feedback, blocks
                heapq.heappush(frontier, (finish, after))
        return dict(feasible=False, states=len(times))

    def audit(self, initial, end, predecessors, times, states):
        cursor = end
        trace = []
        while cursor != initial:
            state, start, finish, action, peak, feedback, blocks = predecessors[cursor]
            trace.append((state, cursor, start, finish, action, peak, feedback, blocks))
            cursor = state
        trace.reverse()
        # The recorded path is a legal complete replay of the exact frame
        # and per-accumulator K order. Every physical packet has one lifetime.
        incoming = []
        peak = 0
        feedback = blocks = 0
        calendar = []
        previous = 0
        for state, after, start, finish, action, local, bytes_used, weight_blocks in trace:
            assert start >= previous and self.live(*after) <= local <= self.scenario.capacity
            previous = finish
            peak = max(peak, local)
            feedback += bytes_used
            blocks += weight_blocks
            if action is None:
                admitted = state[0]
                arrival = self.arrivals[admitted]
                assert (finish, local) == self.intake(admitted, state[1], self.live(*state))
                assert arrival >= start
                incoming.append(arrival)
                calendar.append((arrival, finish, "intake", [admitted // PARTS, admitted % PARTS], local))
            else:
                i, a, b = action
                assert state[1][i] == a and after[1][i] == b
                if self.jobs[i].frames:
                    assert max(self.jobs[i].frames) * PARTS + b <= state[0]
                calendar.append((start, finish, self.jobs[i].name, [a, b], local))
        assert tuple(incoming) == self.arrivals
        assert blocks == sum(len(job.frames) > 0 for job in self.jobs) * PARTS * K_ISSUES_PER_PART
        return dict(feasible=True, finish=times[end], states=states, peak=peak, feedback_bytes=feedback,
                    rhs_blocks=blocks, calendar=calendar)


def verify_capture():
    joined = {}
    evidence = []
    for (call, pair, position), history in cases():
        key = (call, position)
        if pair == 0:
            joined[key] = history
            continue
        first = joined.pop(key)
        assert first[2:] == history[:2]
        frames = first + history[2:]
        packet_hashes = []
        for frame in frames:
            assert len(frame) == PARTS * 3 and all(len(packet) == 256 for packet in frame)
            whole = b"".join(struct.pack("<256H", *packet) for packet in frame)
            pieces = [b"".join(struct.pack("<256H", *packet) for packet in frame[i:i + 3])
                      for i in range(0, len(frame), 3)]
            assert b"".join(pieces) == whole and all(len(part) == CHUNK for part in pieces)
            packet_hashes.append([sha256(part).hexdigest() for part in pieces])
        evidence.append(dict(call=call, position=position, chunks=packet_hashes))
    assert not joined and len(evidence) == 6
    return evidence


def appended_settings():
    # Keep frame starts fixed. The contiguous case has no service gap.
    # The staggered case exposes an interval between physical intakes.
    return [
        Scenario(640, 48, 12 * 1024, 32),
        Scenario(640, 48, 16 * 1024, 128),
        Scenario(640, 128, 12 * 1024, 32),
        Scenario(640, 128, 12 * 1024, 128),
        Scenario(640, 128, 16 * 1024, 128),
    ]


def minimum_capacity(route, scenario, split, feedback):
    # All modeled storage terms are multiples of a 512 B result word.
    lower, upper = 0, scenario.capacity // VECTOR
    witness = None
    while lower <= upper:
        middle = (lower + upper) // 2
        test = Scenario(scenario.pitch, scenario.separation, middle * VECTOR, scenario.read)
        model = Model(route, test, split, feedback)
        answer = model.solve()
        model.live.cache_clear()
        if answer["feasible"]:
            witness = dict(capacity=test.capacity, **answer)
            upper = middle - 1
        else:
            lower = middle + 1
    return witness


def run():
    data = PARENT.read_bytes()
    with ZipFile(PARENT) as archive:
        prior = json.loads(archive.read("result.json"))
    proof = verify_capture()
    output = []
    for scenario in appended_settings():
        for route in ("direct", "winograd"):
            model = Model(route, scenario, split=False, feedback=False)
            nominal = next(record for record in prior["cases"] if record["route"] == route
                           and record["pitch"] == scenario.pitch and record["read_port"] == scenario.read
                           and record["capacity"] == scenario.capacity and record["policy"] == "lifetime")
            if scenario.separation == 48:
                full = model.solve()
                assert nominal["feasible"] == full["feasible"]
                if full["feasible"]:
                    assert nominal["finish"] == full["finish"]
            else:
                full = None
            comparison = []
            for split, feedback, programs in ((False, True, False), (True, True, False),
                                               (True, False, False), (False, True, True),
                                               (True, True, True)):
                model = Model(route, scenario, split, feedback, programs)
                outcome = model.solve()
                comparison.append(dict(split=split, feedback=feedback, programs=programs, **outcome))
                print(route, scenario, split, feedback, programs,
                      outcome.get("finish"), outcome["states"], flush=True)
                model.live.cache_clear()
            output.append(dict(route=route, scenario=vars(scenario), legacy=full, comparison=comparison))
    minima = []
    for separation in (48, 128):
        scenario = Scenario(640, separation, 16 * 1024, 128)
        for route in ("direct", "winograd"):
            for split in (False, True):
                result = minimum_capacity(route, scenario, split, True)
                minima.append(dict(route=route, scenario=vars(scenario), split=split, minimum=result))
                if result is not None:
                    print("capacity", route, separation, split, result["capacity"], result["finish"], flush=True)
    strongest_legacy = [
        dict(route=route, read=read, capacity=capacity, finishes={
            policy: min((r["finish"] for r in prior["cases"] if r["route"] == route
                         and r["policy"] == policy and r["read_port"] == read
                         and r["capacity"] == capacity and r["pitch"] == 640 and r["feasible"]),
                        default=None)
            for policy in ("lifetime", "backing", "packed", "mixed")
        })
        for route in ("direct", "winograd") for read, capacity in ((32, 12288), (128, 16384))
    ]
    return dict(status="complete", capture=proof, parent_sha256=sha256(data).hexdigest(),
                results=output, minima=minima, legacy_static=strongest_legacy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
