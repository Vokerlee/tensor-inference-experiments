"""Find static last-read schedules for two overlapping Wan temporal tiles."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import heapq
from itertools import product
import json
from pathlib import Path

from paired_convolution_lowering import INPUT, OUTPUT
from replay_wan_retained_packets import align, cases
from retained_bf16_packet import RAW_BYTES, encode_exponent


RAW_FRAME = 9 * RAW_BYTES
VECTOR = 512
PORT = 32
FRAMES = 6
SCRATCH = 2 * RAW_BYTES
CAPS = (12 * 1024, 16 * 1024, 20 * 1024)
PITCHES = (384, 640)
MODEL = ("atomic", "lifetime", "backing", "packed", "mixed")
READ_PORTS = (32, 128)


@dataclass(frozen=True)
class Job:
    name: str
    frames: tuple
    parents: tuple
    released: int
    math_ticks: int
    bytes_out: int
    receiver: bool = False


def graph(route, atomic):
    jobs = []

    def node(name, frames=(), parents=(), released=0, math=1, output=VECTOR, receiver=False):
        jobs.append(Job(name, tuple(frames), tuple(parents), released, math, output, receiver))
        return len(jobs) - 1

    def normalize(source, row):
        node(f"rms-{row}", parents=(source,), math=4, output=0, receiver=True)

    if route == "direct":
        for row in range(4):
            previous = ()
            for j in range(3):
                frame = row + j
                step = node(f"direct-{row}-{j}", (frame,), previous,
                            row + 3 if atomic else frame + 1, math=18)
                previous = (step,)
            normalize(step, row)
    else:
        for tile in range(2):
            first = tile * 2
            planes = []
            for p, mask in enumerate(INPUT):
                readers = tuple(first + i for i, coefficient in enumerate(mask) if coefficient)
                planes.append(node(f"plane-{tile}-{p}", readers,
                                   released=first + 4 if atomic else max(readers) + 1,
                                   math=27))
            # Finish each inverse in its established left-to-right order.
            for row, mask in enumerate(OUTPUT):
                selected = [planes[i] for i, coefficient in enumerate(mask) if coefficient]
                step = node(f"inverse-{tile}-{row}-0", parents=selected[:2])
                step = node(f"inverse-{tile}-{row}-1", parents=(step, selected[2]))
                normalize(step, first + row)
    return jobs


def mask(indices):
    return sum(1 << i for i in indices)


class Model:
    def __init__(self, jobs, pitch, capacity, packed, policy, read_port):
        self.jobs = jobs
        self.pitch = pitch
        self.capacity = capacity
        self.packed_sizes = packed
        self.policy = policy
        self.read_port = read_port
        self.can_pack = policy in ("packed", "mixed")
        self.can_back = policy in ("backing", "mixed")
        self.parents = [mask(job.parents) for job in jobs]
        self.readers = [mask(i for i, job in enumerate(jobs) if frame in job.frames)
                        for frame in range(FRAMES)]
        self.dependents = [mask(i for i, job in enumerate(jobs) if parent in job.parents)
                           for parent in range(len(jobs))]
        self.complete = (1 << len(jobs)) - 1

    def live(self, state):
        admitted, done, packed, backed = state
        size = SCRATCH
        for frame in range(admitted):
            if self.readers[frame] & ~done and not backed & (1 << frame):
                size += self.packed_sizes[frame] if packed & (1 << frame) else RAW_FRAME
        for i, job in enumerate(self.jobs):
            if done & (1 << i) and self.dependents[i] & ~done:
                size += job.bytes_out
        return size

    def transitions(self, state, time):
        admitted, done, packed, backed = state
        live = self.live(state)
        deadline = admitted * self.pitch if admitted < FRAMES else float("inf")
        if admitted < FRAMES:
            bit = 1 << admitted
            end = deadline + RAW_FRAME // PORT
            if live + RAW_FRAME <= self.capacity:
                yield (admitted + 1, done, packed, backed), end, "arrive", live + RAW_FRAME, 0
            if self.can_back:
                yield (admitted + 1, done, packed, backed | bit), end, "arrive-backed", live, RAW_FRAME
        yield from self.dispatches(state, time, deadline, live)

    def dispatches(self, state, time, deadline, live):
        admitted, done, packed, backed = state
        for i, job in enumerate(self.jobs):
            bit = 1 << i
            if done & bit or admitted < job.released or self.parents[i] & ~done:
                continue
            future = done | bit
            # A result can overwrite a same-sized parent after its final
            # vector read. Raw source frames have a distinct address pool.
            reuse = any(not self.dependents[src] & ~future and self.jobs[src].bytes_out >= job.bytes_out
                        for src in job.parents)
            peak = live + (job.bytes_out if not reuse else 0)
            if peak > self.capacity:
                continue
            read_ticks = 0
            backing_bytes = 0
            for src in job.frames:
                if backed & (1 << src):
                    read_ticks += RAW_FRAME // PORT + RAW_FRAME // self.read_port
                    backing_bytes += RAW_FRAME
                elif packed & (1 << src):
                    read_ticks += (self.packed_sizes[src] + self.read_port - 1) // self.read_port + 9
                else:
                    read_ticks += RAW_FRAME // self.read_port
            duration = read_ticks + job.math_ticks
            if time + duration <= deadline:
                # A dead source has no further layout obligations.
                remaining = mask(src for src in range(admitted) if self.readers[src] & ~future)
                yield (admitted, future, packed & remaining, backed & remaining), time + duration, job.name, peak, backing_bytes
        if not (self.can_pack or self.can_back):
            return
        for src in range(admitted):
            bit = 1 << src
            if not self.readers[src] & ~done or (packed | backed) & bit:
                continue
            if self.can_pack:
                size = self.packed_sizes[src]
                # Frame packing reserves the destination before releasing
                # raw, with the shared two-packet scratch already charged.
                peak = live + size
                duration = RAW_FRAME // self.read_port + size // PORT + 9
                if size < RAW_FRAME and peak <= self.capacity and time + duration <= deadline:
                    yield (admitted, done, packed | bit, backed), time + duration, "pack", peak, 0
            if self.can_back:
                duration = RAW_FRAME // self.read_port + RAW_FRAME // PORT
                if time + duration <= deadline:
                    yield (admitted, done, packed, backed | bit), time + duration, "spill", live, RAW_FRAME

    def solve(self):
        initial = (0, 0, 0, 0)
        times = {initial: 0}
        predecessors = {}
        frontier = [(0, initial)]
        while frontier:
            tick, state = heapq.heappop(frontier)
            if times[state] != tick:
                continue
            if state[:2] == (FRAMES, self.complete):
                return self.audit(initial, state, predecessors, tick, len(times))
            for after, end, action, peak, backing in self.transitions(state, tick):
                if end >= times.get(after, float("inf")):
                    continue
                times[after] = end
                predecessors[after] = state, tick, end, action, peak, backing
                heapq.heappush(frontier, (end, after))
        return dict(feasible=False, states=len(times))

    def audit(self, initial, state, predecessors, finish, states):
        path = []
        arrivals = []
        backing_bytes = 0
        high_water = 0
        while state != initial:
            before, start, end, action, peak, backing = predecessors[state]
            if self.live(state) > peak or peak > self.capacity:
                raise ValueError("invalid witness live interval")
            if action.startswith("arrive"):
                arrivals.append(before[0] * self.pitch)
            path.append((start, end, action, peak))
            high_water = max(high_water, peak)
            backing_bytes += backing
            state = before
        if sorted(arrivals) != [i * self.pitch for i in range(FRAMES)]:
            raise ValueError("missed a fixed source arrival")
        path.reverse()
        if path[-1][1] != finish or any(left[1] > right[0] for left, right in zip(path, path[1:])):
            raise ValueError("overlapping service or inconsistent completion")
        return dict(feasible=True, finish=finish, states=states, peak=high_water,
                    backing_bytes=backing_bytes, calendar=path)


def packed_frames():
    shared = {}
    for (call, pair, position), history in cases():
        key = (call, position)
        if pair == 0:
            shared[key] = history
            continue
        first = shared.pop(key)
        if first[2:] != history[:2]:
            raise ValueError("archived adjacent windows no longer share frames")
        joined = first + history[2:]
        sizes = tuple(sum(min(RAW_BYTES, align(len(encode_exponent(packet)), PORT))
                          for packet in frame) for frame in joined)
        yield key, sizes
    if shared:
        raise ValueError("unmatched captured window")


def run():
    frames = list(packed_frames())
    if len(frames) != FRAMES:
        raise ValueError("expected six independent captured source spans")
    results = []
    for route, pitch, cap, policy, read_port in product(("direct", "winograd"), PITCHES, CAPS, MODEL, READ_PORTS):
        jobs = graph(route, atomic=policy == "atomic")
        contents = frames if policy in ("packed", "mixed") else [(None, (RAW_FRAME,) * FRAMES)]
        for source, sizes in contents:
            replay = Model(jobs, pitch, cap, sizes, policy, read_port)
            outcome = replay.solve()
            results.append(dict(route=route, pitch=pitch, capacity=cap, policy=policy,
                                source=source, packed_frame_bytes=sizes, read_port=read_port, **outcome))
    readers = {route: [tuple(j.name for j in graph(route, False) if frame in j.frames)
                      for frame in range(FRAMES)] for route in ("direct", "winograd")}
    return dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                raw_frame_bytes=RAW_FRAME, port=PORT, scratch=SCRATCH,
                readers=readers, cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
