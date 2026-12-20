"""Verify a two-outcome GRN format guard with a carried port reservation."""

import argparse
import gzip
import json
from pathlib import Path

from grn_aligned_tail import ARCHIVE, COMPACT, FORMATS, HEAD, RAW, ROOT, AlignedTail, PICKS


ALIGNED = ROOT / "reports/statistics/2026-12-20-grn-aligned-tail/result.json.gz"
ARENA = 49_408
PREPARE = 2
WINDOW = 73
DURATION = 54
AGGRESSIVE = "int8+int8"


class CarryIn(AlignedTail):
    def __init__(self, packets, plan, switch, busy, guard):
        super().__init__(packets, plan, switch, roots=2, charge=True, copied=False)
        self.guard = guard
        self.busy = busy
        self.reserved = False
        self.decision = None

    def pending_projection_wait(self, tick):
        if self.guard == "serial":
            return super().pending_projection_wait(tick)
        if self.guard == "overlap":
            assert HEAD // self.lanes == PREPARE
            return max(0, self.port_ready - tick - PREPARE)
        return 0

    def start_receiver(self, tick):
        if not self.reserved and self.scalar_ready is not None:
            assert tick == self.last_source_tick and self.scalar_ready - tick == WINDOW
            assert not self.port_ready
            self.port_ready = tick + self.busy
            self.reserved = True
        super().start_receiver(tick)

    def finish_vector(self, tick):
        if self.vector[1] == "encode":
            self.decision = tick - self.last_source_tick
        super().finish_vector(tick)


def measure(block, recipe, switch, busy, guard):
    plan = () if recipe == "raw" else (recipe,)
    packets = [block["records"][0]["choices"][recipe]] if plan else []
    packets.extend([RAW] * (len(PICKS) - len(packets)))
    cal = CarryIn(packets, plan, switch, busy, guard)
    result = cal.execute()
    return dict(recipe=recipe, decision=cal.decision, **{key: result[key] for key in
                ("finish", "first_full", "first_attempt", "physical_peak", "committed")})


def compare(block, baseline):
    result = []
    for switch in (0, 8):
        limit = WINDOW - DURATION - switch + PREPARE
        for busy in (0, limit - 1, limit, limit + 1):
            rows = {r: measure(block, r, switch, busy, "overlap") for r in ("raw", *FORMATS, "all")}
            raw = rows["raw"]
            deadlines = {key: raw[key] for key in ("first_full", "finish")}
            valid = [row for row in rows.values() if row["physical_peak"] <= ARENA
                     and all(row[end] <= tick for end, tick in deadlines.items())]
            best = min(valid, key=lambda row: (row["finish"], row["first_full"], row["physical_peak"],
                                              row["recipe"] != "raw", row["recipe"]))
            if not busy:
                for recipe in ("raw", "wide", COMPACT, AGGRESSIVE):
                    anchor = next(row for row in baseline["cases"] if row["charge"] and not row["copied"]
                                  and row["roots"] == 2 and row["switch"] == switch
                                  and row["plan"] == ([] if recipe == "raw" else [recipe]))
                    assert all(rows[recipe][key] == anchor[key] for key in
                               ("first_full", "finish", "first_attempt", "physical_peak", "committed"))
            trials = []
            for recipe in (COMPACT, AGGRESSIVE):
                accepted = block["records"][0]["choices"][recipe][1] != RAW[1]
                time = DURATION + switch + max(0, busy - PREPARE) - (0 if accepted else 2)
                shadow = measure(block, recipe, switch, busy, "shadow")
                serial = measure(block, recipe, switch, busy, "serial")
                overlap = rows[recipe]
                assert shadow["decision"] == time
                assert (overlap["decision"] is not None) == (busy <= limit)
                assert (serial["decision"] is not None) == (busy <= limit - PREPARE)
                assert overlap["physical_peak"] <= ARENA
                if busy <= limit:
                    assert overlap["decision"] <= WINDOW
                    assert all(overlap[key] <= raw[key] for key in deadlines)
                trials.append(dict(recipe=recipe, accepted=accepted, expected_shadow_decision=time,
                                   serial=serial, overlap=overlap, shadow=shadow))
            result.append(dict(switch=switch, port_busy=busy, robust_limit=limit, raw_deadlines=deadlines,
                               static_best=best, trials=trials))
    return dict(block=block["block"], cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    numerical, baseline = [json.loads(gzip.decompress(p.read_bytes()))["blocks"] for p in (ARCHIVE, ALIGNED)]
    args.output.write_text(json.dumps([compare(a, b) for a, b in zip(numerical, baseline, strict=True)],
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
