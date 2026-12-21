"""Price exact backing from an existing producer or consumer read on GRN."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_grn_decision_copy import DecisionCapture
from check_grn_late_reader import LateService, measure
from grn_aligned_tail import ARCHIVE, LINE, rounded
from grn_guarded_port_window import AGGRESSIVE, ARENA, COMPACT, PICKS, RAW, ROOT, CarryIn
from grn_shared_producer_service import HEAD_BYTES


PARENT = ROOT / "reports/statistics/2026-12-20-grn-late-reader/result.json.gz"
PREVIOUS = ROOT / "reports/statistics/2026-12-21-grn-decision-copy/result.json"
COPIED_BEATS = HEAD_BYTES // LINE


class NoCaptureCalendar(LateService):
    """Expose the no-copy calendar, with the side reader still on backing."""

    def __init__(self, packets, plan, switch, reader):
        super().__init__(packets, plan, switch, 23, "shadow", (), reader, True)
        self.live = {}
        self.head_published = None

    def finish_source(self, tick):
        CarryIn.finish_source(self, tick)
        if self.seen == 1:
            self.head_published = tick

    def start_receiver(self, tick):
        CarryIn.start_receiver(self, tick)

    def observe_arena(self):
        peak, detail = self.physical_peak, self.peak_detail
        self.physical_peak = 0
        super().observe_arena()
        self.live[self.tick] = max(self.live.get(self.tick, 0), self.physical_peak)
        if peak > self.physical_peak:
            self.physical_peak, self.peak_detail = peak, detail

    def run(self):
        return CarryIn.execute(self)


class PackedPairCapture(DecisionCapture):
    """Account for early retirement of the input pair at certificate completion."""

    def observe_arena(self):
        # The proposed encoder must leave only its aligned compact packet
        # and finish all reads of the original pair at certificate time.
        original = self.pair_bytes
        if original and self.numeric_ready is not None and self.tick >= self.numeric_ready:
            self.pair_bytes = rounded(self.packets[0][0])
        try:
            super().observe_arena()
        finally:
            self.pair_bytes = original


def earliest_writes(releases, busy, deadline):
    slots = []
    floor = 0
    for release in releases:
        tick = max(release, floor)
        while tick in busy:
            tick += 1
        if tick + 1 > deadline:
            return None
        slots.append(tick)
        floor = tick + 1
    return slots


def overlay(cal, releases, separate_port=False):
    busy = set()
    if not separate_port:
        busy = {tick for a, b, _, _, _ in cal.transfers for tick in range(a, b)}
    starts = earliest_writes(releases, busy, cal.reader[0])
    if starts is None:
        return None
    staged = {
        tick: LINE * sum(a <= tick <= w for a, w in zip(releases, starts, strict=True))
        for tick in range(min(releases), max(starts) + 1)
    }
    assert all(tick in cal.live for tick in staged)
    peak = max(cal.physical_peak, max(cal.live[t] + n for t, n in staged.items()))
    return dict(releases=releases, writing=[[t, t + 1] for t in starts],
                max_fifo=max(staged.values()), local_peak=peak,
                dedicated_bytes=max(staged.values()),
                backing_bytes=HEAD_BYTES, port_beats=COPIED_BEATS)


def row_summary(block, frozen, previous, switch, recipe):
    case = next(row for row in frozen["rows"] if row["switch"] == switch and
                row["kind"] == "backed-reader" and row["cap"] == ARENA)
    reader = tuple(case["reader"])
    early = measure(block, recipe, switch, 23, "shadow", (), reader, True)
    packets = [block["records"][0]["choices"][recipe], *([RAW] * (len(PICKS) - 1))]
    accepted = packets[0][1] != RAW[1]
    cal = NoCaptureCalendar(packets, (recipe,), switch, reader)
    bare = cal.run()
    assert all(early[key] == bare[key] for key in ("first_full", "finish", "physical_peak", "committed"))
    assert [t for t in early["trace"] if t[3] != "late-head-capture"] == cal.transfers
    assert cal.head_published == early["capture"][0]
    producer = overlay(cal, [cal.head_published] * COPIED_BEATS)
    assert producer is not None and producer["writing"][-1][1] <= early["capture"][1]
    outcome = {"producer_fork": producer}
    if accepted:
        packed = PackedPairCapture(packets, (recipe,), switch, reader, "decision-local").checked_result()
        old = previous["outcomes"]["decision-local"]
        assert all(packed[k] == old[k] for k in ("first_full", "finish", "committed"))
        assert list(packed["capture"]) == old["capture"]
        outcome["accepted_pair_reuse"] = {k: packed[k] for k in
                                          ("first_full", "finish", "physical_peak", "capture", "peak_detail")}
    else:
        paid = [t for t in cal.transfers if t[3] == "final-head-read" and t[4] == 0]
        assert len(paid) == 1 and paid[0][1] - paid[0][0] == COPIED_BEATS
        releases = list(range(paid[0][0] + 1, paid[0][1] + 1))
        outcome.update(
            fallback_read=paid[0],
            shared_read_fork=overlay(cal, releases),
            separate_read_fork=overlay(cal, releases, separate_port=True),
        )
    return dict(block=block["block"], switch=switch, recipe=recipe, accepted=accepted,
                early={k: early[k] for k in ("first_full", "finish", "physical_peak", "capture")},
                reader=reader, outcomes=outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [ARCHIVE.read_bytes(), PARENT.read_bytes(), PREVIOUS.read_bytes()]
    blocks = json.loads(gzip.decompress(files[0]))["blocks"]
    baseline = json.loads(gzip.decompress(files[1]))["rows"]
    indexed = {(r["block"], r["switch"], r["recipe"]): r
               for r in json.loads(files[2])["rows"]}
    rows = [row_summary(block, frozen, indexed[(block["block"], switch, recipe)], switch, recipe)
            for block, frozen in zip(blocks, baseline, strict=True)
            for switch in (0, 8) for recipe in (COMPACT, AGGRESSIVE)]
    assert len(rows) == 12 and sum(r["accepted"] for r in rows) == 8
    for row in rows:
        print(row["block"], row["switch"], row["recipe"], row["outcomes"])
    args.output.write_text(json.dumps(dict(arena=ARENA, rows=rows,
                                          input_sha256=[sha256(f).hexdigest() for f in files]),
                                     separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
