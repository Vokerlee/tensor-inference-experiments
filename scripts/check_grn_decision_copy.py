"""Price late exact GRN capture without changing the saved format outcomes."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_grn_late_reader import LateService, measure
from grn_aligned_tail import ARCHIVE, LINE
from grn_guarded_port_window import AGGRESSIVE, ARENA, COMPACT, PICKS, RAW, ROOT, CarryIn
from grn_shared_producer_service import HEAD_BYTES


PARENT = ROOT / "reports/statistics/2026-12-20-grn-late-reader/result.json.gz"
POLICIES = ("decision-local", "accept-only-local", "decision-dedicated")


class DecisionCapture(LateService):
    """Move capture to certificate completion, before a destructive write."""

    def __init__(self, packets, plan, switch, reader, policy):
        super().__init__(packets, plan, switch, 23, "shadow", (), reader, True)
        self.policy = policy
        self.numeric_ready = None

    def finish_source(self, tick):
        CarryIn.finish_source(self, tick)

    def start_receiver(self, tick):
        CarryIn.start_receiver(self, tick)

    def capture_source(self, tick):
        assert self.capture is None and self.head[0] == HEAD_BYTES and self.mode[0] == RAW[1]
        end = LateService.transfer(self, tick, 2 * HEAD_BYTES, "late-head-capture", 0)
        self.capture = end - 2 * HEAD_BYTES // LINE, end
        return end

    def transfer(self, tick, amount, action, row):
        if action == "record-write":
            assert row == 0 and self.numeric_ready is None
            self.numeric_ready = tick
            tick = self.capture_source(tick)
        return super().transfer(tick, amount, action, row)

    def finish_vector(self, tick):
        _, action, row = self.vector
        if action == "encode" and self.packets[row][1] == RAW[1]:
            assert row == 0 and self.numeric_ready is None
            self.numeric_ready = tick
            if self.policy == "accept-only-local":
                assert tick < self.reader[0]
                self.evacuate = False
                self.windows = (self.reader,)
            else:
                self.capture_source(tick)
        super().finish_vector(tick)

    def additional_ranges(self):
        if self.policy == "decision-dedicated":
            # The separate 256 B latch is charged outside the shared arena.
            return {}
        return super().additional_ranges()

    def checked_result(self):
        result = CarryIn.execute(self)
        assert self.numeric_ready is not None
        spans = sorted([*self.windows, *((a, b) for a, b, _, _, _ in self.transfers)])
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        assert result["first_full"] <= self.reader[0] < self.reader[1] < result["finish"]
        for start, _, _, action, _ in self.transfers:
            if action == "record-write":
                assert self.capture is not None and self.capture[1] <= start
        if self.capture:
            assert self.numeric_ready <= self.capture[0] < self.capture[1] <= self.reader[0]
        else:
            assert self.reader in self.windows
        base = result["last_source_tick"]
        fields = ("first_full", "finish", "physical_peak", "peak_detail", "committed", "port_lines")
        return {
            **{name: result[name] for name in fields},
            "source_done": base,
            "scalar_ready": result["scalar_ready"],
            "numeric_ready": self.numeric_ready,
            "capture": self.capture,
            "backing_bytes": HEAD_BYTES if self.capture else 0,
            "dedicated_staging_bytes": LINE if self.policy == "decision-dedicated" else 0,
            "relevant_transfers": [t for t in self.transfers if t[3] in
                                   {"certificate-read", "record-write", "late-head-capture"}],
        }


def compare(block, baseline):
    rows = []
    for case in baseline["rows"]:
        if case["kind"] != "backed-reader" or case["cap"] != ARENA:
            continue
        switch = case["switch"]
        reader = tuple(case["reader"])
        for recipe in (COMPACT, AGGRESSIVE):
            early = measure(block, recipe, switch, 23, "shadow", (), reader, True)
            frozen = case["outcomes"][recipe]["metrics"]
            assert all(early[key] == frozen[key] for key in
                       ("first_full", "finish", "physical_peak", "decision", "committed"))
            packets = [block["records"][0]["choices"][recipe], *([RAW] * (len(PICKS) - 1))]
            accepted = packets[0][1] != RAW[1]
            outcomes = {}
            for policy in POLICIES:
                model = DecisionCapture(packets, (recipe,), switch, reader, policy)
                result = model.checked_result()
                assert result["committed"] == early["committed"]
                assert result["numeric_ready"] == early["last_source_tick"] + early["decision"] - (
                    next(t[2] for t in early["trace"] if t[3] == "record-write") if accepted else 0)
                outcomes[policy] = {
                    **result,
                    "delta_from_early": {k: result[k] - early[k] for k in ("first_full", "finish")},
                    "delta_from_raw": {k: result[k] - case["raw"][k] for k in ("first_full", "finish")},
                }
            rows.append(dict(block=block["block"], switch=switch, recipe=recipe, accepted=accepted,
                             reader=reader, early=frozen, raw=case["raw"], outcomes=outcomes))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [ARCHIVE.read_bytes(), PARENT.read_bytes()]
    blocks = json.loads(gzip.decompress(files[0]))["blocks"]
    baseline = json.loads(gzip.decompress(files[1]))["rows"]
    rows = [row for block, frozen in zip(blocks, baseline, strict=True)
            for row in compare(block, frozen)]
    assert len(rows) == 12 and sum(row["accepted"] for row in rows) == 8
    for policy in POLICIES:
        print(policy, Counter((r["accepted"],
                               r["outcomes"][policy]["physical_peak"] <= ARENA,
                               max(r["outcomes"][policy]["delta_from_raw"].values()) <= 0)
                              for r in rows))
    args.output.write_text(json.dumps(dict(arena=ARENA, rows=rows,
                                          input_sha256=[sha256(f).hexdigest() for f in files]),
                                     indent=2) + "\n")


if __name__ == "__main__":
    main()
