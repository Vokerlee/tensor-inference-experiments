"""Event check for spatial return schedules at fixed panel and overwrite costs."""
import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

from inverse_fanout import inverse_columns

N = 512
LOAD = 256
HOLD = 384
FAN = tuple(tuple(i for i, v in enumerate(col) if v) for col in inverse_columns())


class Calendar:
    """Issue time is used for both streams by removing the common return delay."""

    def __init__(self, slots, paired):
        self.paired = paired
        self.slots = [None] * slots
        self.last = [-HOLD] * slots
        self.panels = defaultdict(list)
        for t, targets in enumerate(FAN):
            self.panels[len(targets)].append(t)
        self.t = 0
        self.next_tile = [0] * len(FAN)
        self.fifo = deque()
        self.pending = 0
        self.peak = 0
        self.peak_work = 0
        self.programs = 0
        self.tightest = None
        self.done = set()
        self.dual = 0

    def write(self, updates):
        assert len(updates) <= 2
        assert len({bank for _, _, bank in updates}) == len(updates)
        sources = {(p, i) for p, i, _ in updates}
        assert self.paired or len(sources) <= 1
        self.dual += int(len(sources) == 2)
        for key in updates:
            plane, tile, bank = key
            assert key not in self.done and tile < self.next_tile[plane]
            assert bank in FAN[plane]
            self.done.add(key)
        self.t += 1

    def take(self, count):
        batch = []
        while self.fifo and len(batch) < count:
            source = self.fifo[0]
            batch.append(source.popleft())
            self.pending -= 1
            if not source:
                self.fifo.popleft()
                if not self.paired:
                    break
        return batch

    def program(self, slot, width):
        if self.slots[slot] is not None:
            wait = self.t - self.last[slot]
            assert wait >= HOLD
            assert self.next_tile[self.slots[slot]] == N
            self.tightest = min(wait, self.tightest or wait)
        self.slots[slot] = self.panels[width].pop()
        self.programs += 1
        for _ in range(LOAD):
            self.write(self.take(2))

    def issue(self, slot, start=0):
        p = self.slots[slot]
        tile = self.next_tile[p]
        assert tile < N
        self.next_tile[p] += 1
        banks = FAN[p]
        if len(banks) == 8:
            self.fifo.append(deque((p, tile, (start + j) % 8) for j in range(8)))
            self.pending += 8
            banks = ()
        for offset in (0, 2):
            now = [(p, tile, b) for b in banks[offset:offset+2]]
            if not now or self.paired:
                now += self.take(2 - len(now))
            self.write(now)
        self.last[slot] = self.t
        self.peak = max(self.peak, len(self.fifo))
        self.peak_work = max(self.peak_work, self.pending)

    def repeat(self, count, slots, start=0):
        for _ in range(count):
            for slot in slots:
                self.issue(slot, start)

    def two_sources(self):
        self.program(0, 8)
        self.repeat(128, (0,))
        self.program(1, 1)
        b, = FAN[self.slots[1]]
        self.repeat(80, (0, 1, 0, 1, 0, 1, 1), b)
        self.repeat(72, (0,))
        for _ in range(24):
            for delta in (1, 2, 0):
                self.issue(0, b + delta)
        self.repeat(192, (1,))

    def one_source(self):
        self.program(0, 8)
        self.repeat(128, (0,))
        self.program(1, 2)
        self.repeat(128, (0, 1, 1))
        self.repeat(256, (1,))
        self.repeat(192, (0,))
        self.program(1, 2)
        self.repeat(64, (0,))
        self.repeat(N, (1,))

    def three_slots(self):
        for slot, width in enumerate((8, 1, 2)):
            self.program(slot, width)
        b, = FAN[self.slots[1]]
        self.repeat(256, (0, 1, 0, 1, 2), b)
        self.repeat(256, (2,))

    def finish(self):
        for _ in range(8):
            if len(self.slots) == 3:
                self.three_slots()
            elif self.paired:
                self.two_sources()
            else:
                self.one_source()
            assert not self.fifo
        slot = 0
        for width in (4, 2, 1):
            while self.panels[width]:
                self.program(slot, width)
                self.repeat(N, (slot,))
                slot = 1 - slot
        assert not self.fifo and self.next_tile == [N] * 64
        assert self.t == 64 * (LOAD + 2*N) and self.programs == 64
        assert len(self.done) == N * sum(map(len, FAN)) == N * 216
        return dict(contexts=len(self.slots), distinct_sources=self.paired,
                    issues=sum(self.next_tile), programs=self.programs,
                    frames=self.t, writes=len(self.done), two_source_frames=self.dual,
                    shortest_hold=self.tightest, pending_updates=self.peak_work,
                    unfinished_vectors=self.peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = [Calendar(2, True).finish(), Calendar(2, False).finish(),
              Calendar(3, True).finish()]
    assert [r["unfinished_vectors"] for r in checks] == [72, 96, 1]
    args.output.write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
