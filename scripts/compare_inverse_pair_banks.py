"""Price inverse pair placement with finite abstract result bank ports."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import ceil

from audit_ltx_streamed_inverse_service import request_plan
from ltx_banked_lowering_schedule import RHS_BYTES
from replay_inverse_pair_reuse import PANELS, ROW_SERVICE, TILES, VECTOR_BYTES

import json


@dataclass(frozen=True)
class Ports:
    banks: int
    width: int
    split: bool
    stripes: int


class Calendar:
    def __init__(self, ports):
        self.ports = ports
        self.used = Counter()

    def vector(self, pair, word):
        lanes = self.ports.stripes
        return {(pair * 2 * lanes + word * lanes + i) % self.ports.banks: VECTOR_BYTES // lanes
                for i in range(lanes)}

    def allocate(self, earliest, reads, writes):
        ports = self.ports
        demand = Counter()
        for role, vectors in (("read", reads), ("write", writes)):
            for pair, word in vectors:
                for bank, size in self.vector(pair, word).items():
                    demand[bank, role if ports.split else "shared"] += size
        duration = max((ceil(amount / ports.width) for amount in demand.values()), default=1)
        # Shared read-modify-write needs its reads before the final writes;
        # reserve a contiguous service envelope and preserve the original
        # vector-level dependencies across envelopes.
        tick = earliest
        while any(self.used[cycle, bank, role] + min(ports.width, amount - beat * ports.width) > ports.width
                  for (bank, role), amount in demand.items()
                  for beat, cycle in enumerate(range(tick, tick + ceil(amount / ports.width)))):
            tick += 1
        for (bank, role), amount in demand.items():
            for beat in range(ceil(amount / ports.width)):
                self.used[tick + beat, bank, role] += min(ports.width, amount - beat * ports.width)
        return tick, duration


def run(batches, mode, pairs, ports):
    matrix = horizontal = vertical = link = receiver = 0
    released = [0] * pairs
    panels = [0] * TILES
    statistics = Counter()
    for count, requests in batches:
        assert count == TILES
        calendar = Calendar(ports) if ports else None
        matrix = max(matrix, link)
        for prepared, missing, mark in requests:
            matrix = max(matrix, prepared) + 1 + ceil(RHS_BYTES / 4096) * missing
            if mark is None:
                continue
            tile, plane = mark
            row, col = divmod(plane, 4)
            slot = tile if mode != "queue" else min(range(pairs), key=released.__getitem__)
            handoff = slot if mode == "alias" else TILES + slot
            start = max(matrix, horizontal)
            if mode == "alias" and col == 0:
                start = max(start, released[slot])
            if col == 3 and mode != "alias":
                # A banked write may occupy multiple beats. Conservatively
                # start it after the receiving slot's last read.
                start = max(start, released[slot] if calendar else released[slot] - 1)

            reads = [(tile, i) for i in ((), (0,), (0, 1), (1,))[col]]
            writes = [(tile, i) for i in ((0,), (0, 1), (0, 1), (1,))[col]]
            if col == 3 and mode != "alias":
                reads.append((tile, 0))
                writes = [(handoff, 0), (handoff, 1)]
            if calendar:
                served, duration = calendar.allocate(start, reads, writes)
                statistics["horizontal_wait"] += served - start
                statistics["horizontal_extra_beats"] += duration - 1
                start = served
            else:
                duration = 1
            horizontal = start + duration
            matrix = horizontal - 1
            if col != 3:
                continue

            next_vertical = max(horizontal, vertical)
            if calendar:
                served, beats = calendar.allocate(next_vertical, [(handoff, 0), (handoff, 1)], [])
                statistics["vertical_wait"] += served - next_vertical
            else:
                served, beats = next_vertical, 1
            vertical = served + ROW_SERVICE[row] + beats - 1
            released[slot] = vertical
            if row >= 2:
                link = max(link, vertical) + 8
            if row == 3:
                panels[tile] += 1
                if panels[tile] == PANELS:
                    receiver = max(receiver, link) + 12 * PANELS + 4
    return dict(norm=receiver, link=link, **statistics)


def main():
    batches, loads, _, _ = request_plan(1024, PANELS, 1, "weight-major/8", "horizontal32")
    assert loads == 1536
    controls = {mode: run(batches, mode, pairs, None)
                for mode, pairs in (("named", 8), ("alias", 8), ("queue", 7))}
    assert {row["norm"] for row in controls.values()} == {29356}
    records = []
    for width, split, stripes in product((256, 512), (False, True), (1, 2)):
        ports = Ports(4, width, split, stripes)
        for mode, pairs in (("named", 8), ("alias", 8), ("queue", 4), ("queue", 7)):
            data_kib = 28 + (0 if mode == "alias" else pairs)
            result = run(batches, mode, pairs, ports)
            assert result["norm"] >= 29356
            records.append(dict(width=width, split=split, stripes=stripes, mode=mode,
                                pairs=pairs, data_kib=data_kib, **result))
    print(json.dumps(dict(controls=controls, records=records), indent=2))


if __name__ == "__main__":
    main()
