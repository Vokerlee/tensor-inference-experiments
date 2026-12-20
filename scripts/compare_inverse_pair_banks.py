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
        reads_by_bank, writes_by_bank = Counter(), Counter()
        for totals, vectors in ((reads_by_bank, reads), (writes_by_bank, writes)):
            for pair, word in vectors:
                totals.update(self.vector(pair, word))
        read_beats = max((ceil(amount / ports.width) for amount in reads_by_bank.values()), default=0)
        write_beats = max((ceil(amount / ports.width) for amount in writes_by_bank.values()), default=0)
        # One-beat split ports can read at the beginning and write at
        # the end of one tick. Multibeat updates use read and write phases.
        write_offset = 0 if ports.split and read_beats <= 1 and write_beats <= 1 else read_beats
        duration = max(1, read_beats, write_offset + write_beats)
        beats = []
        for phase, totals, offset in (("read", reads_by_bank, 0), ("write", writes_by_bank, write_offset)):
            role = phase if ports.split else "shared"
            for bank, amount in totals.items():
                beats.extend((offset + beat, bank, role, min(ports.width, amount - beat * ports.width))
                             for beat in range(ceil(amount / ports.width)))
        tick = earliest
        while any(self.used[tick + beat, bank, role] + size > ports.width
                  for beat, bank, role, size in beats):
            tick += 1
        for beat, bank, role, size in beats:
            self.used[tick + beat, bank, role] += size
        return tick, duration


def run(batches, mode, pairs, ports, *, record=None):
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
            if record is not None:
                record["handoff"].append((handoff, start, vertical))
            if row >= 2:
                link = max(link, vertical) + 8
            if row == 3:
                panels[tile] += 1
                if panels[tile] == PANELS:
                    receiver = max(receiver, link) + 12 * PANELS + 4
                    if record is not None:
                        record["normalize"].append(receiver)
        if record is not None:
            for key, amount in calendar.used.items():
                total = record["banks"].get(key, 0) + amount
                assert total <= ports.width
                record["banks"][key] = total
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
