"""Price stored GRN records on an aligned shared port in the reciprocal tail."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_grn_reciprocal_retention import storage
from grn_fixed_format_tail import (
    ARENA, FORMATS, HEAD, HEAD_BYTES, ISSUE, PICKS, RAW, RETURN, ROOT, WIDE_PAIR, FixedFormatReplay,
    simulate,
)
from grn_shared_producer_service import MAX_COMPACT, TAIL_BYTES


ARCHIVE = ROOT / "reports/statistics/2026-12-20-grn-fixed-format-tail/result.json.gz"
LINE = 256
COMPACT = "bf16+int8"
UNIFORM = ((), *(tuple([kind] * n) for kind in (*FORMATS, "all") for n in (1, 2)))
MIXED = tuple(plan for plan in product(FORMATS, repeat=2) if plan[0] != plan[1])
SHORT_WINDOW = ((), (COMPACT,), ("wide",), ("wide", "wide"))
PAYLOAD = {kind: sum(storage(name, 128) for name in kind.split("+"))
           for kind in FORMATS if kind != "wide"}
PAYLOAD["all"] = MAX_COMPACT


def rounded(size):
    return ((size + LINE - 1) // LINE) * LINE


class AlignedTail(FixedFormatReplay):
    """Use one striped record port, leaving the published FC1 phase in place."""

    def __init__(self, packets, plan, switch, roots, charge, copied):
        super().__init__(packets, plan, switch, roots, ARENA)
        self.charge = charge
        self.copied = copied
        self.port_ready = 0
        self.transfers = []
        self.line_padding = 0
        self.retained_records = {}
        self.physical_peak = 0
        self.peak_detail = {}
        self.rejected_by_service = 0

    def transfer(self, tick, amount, action, row):
        if not amount:
            return tick
        lines = rounded(amount) // LINE
        start = max(tick, self.port_ready) if self.charge else tick
        end = start + (lines if self.charge else 0)
        self.port_ready = end
        self.transfers.append((start, end, lines, action, row))
        return end

    def vector_start(self, tick, action, row, work):
        if action == "encode":
            tick = self.transfer(tick, WIDE_PAIR, "certificate-read", row)
        elif action == "normal":
            tick = self.transfer(tick, TAIL_BYTES, "final-tail-read", row)
            if "+" not in self.mode[row]:
                tick = self.transfer(tick, self.head[row], "final-head-read", row)
        elif action == "merge":
            tick = self.transfer(tick, self.retained_records[row], "merge-read", row)
        super().vector_start(tick, action, row, work)
        if action == "encode":
            size, state = self.packets[row]
            if state != RAW[1]:
                end = self.transfer(self.vector[0], size, "record-write", row)
                self.vector = end, action, row

    def finish_vector(self, tick):
        _, action, row = self.vector
        if action == "encode":
            self.line_padding += rounded(self.packets[row][0]) - self.packets[row][0]
        if action == "merge":
            del self.retained_records[row]
        super().finish_vector(tick)

    def pending_projection_wait(self, tick):
        return max(0, self.port_ready - tick)

    def start_receiver(self, tick):
        # Admission uses the fixed recipe's upper storage cost, rather
        # than the record's future acceptance decision.
        limit = self.limit
        before = self.matrix
        final = self.ready
        head = self.head[final] if final is not None else 0
        if self.pre is None and self.prepared < limit and self.scalar_ready is not None and tick < self.scalar_ready:
            kind = self.plan[self.prepared]
            wide = kind == "wide"
            switch = self.switch if self.last_matrix == "producer" else 0
            encode = 0 if wide else (self.encoding_work(self.prepared) + self.lanes - 1) // self.lanes
            work = HEAD // self.lanes + 4 * ISSUE + switch + encode
            exported = 2 * HEAD_BYTES + WIDE_PAIR
            if not wide:
                exported += WIDE_PAIR + rounded(PAYLOAD[kind])
            port = (exported // LINE + self.pending_projection_wait(tick)) if self.charge else 0
            if tick + work + port > self.scalar_ready:
                self.limit = self.prepared
                self.rejected_by_service |= int(tick + work <= self.scalar_ready)
        super().start_receiver(tick)
        self.limit = limit
        if before is None and self.matrix:
            stop, action, row = self.matrix
            if action == "projection":
                read_end = self.transfer(tick, 2 * HEAD_BYTES, "projection-read", row)
                stop = self.transfer(stop + read_end - tick, WIDE_PAIR, "projection-write", row)
                self.matrix = stop, action, row
            elif action == "final-compact":
                self.line_padding -= rounded(head) - head
                self.retained_records[row] = rounded(head)

    def additional_ranges(self):
        return {}

    def observe_arena(self):
        super().observe_arena()
        pending_return = rounded(RETURN) if self.matrix and self.matrix[1].startswith("final-") else 0
        scratch = rounded(6 * self.source_width()) if self.source else 0
        copy = 0
        if self.copied and self.vector and self.vector[1] == "encode":
            size, mode = self.packets[self.vector[2]]
            copy = rounded(size) if mode != RAW[1] else 0
        held = sum(self.retained_records.values())
        fields = dict(records=self.used + self.line_padding, normalization=rounded(self.normalize_bytes),
                      projected_pair=rounded(self.pair_bytes), output=rounded(self.output_bytes),
                      pending_return=pending_return, source_scratch=scratch, pending_copy=copy,
                      pending_merge=held)
        fields.update(self.additional_ranges())
        total = sum(fields.values())
        if total > self.physical_peak:
            self.physical_peak = total
            self.peak_detail = fields

    def execute(self):
        outcome = super().execute()
        assert self.line_padding == 0 and not self.retained_records
        if self.charge:
            assert all(a[1] <= b[0] for a, b in zip(self.transfers, self.transfers[1:]))
        totals = Counter()
        for _, _, lines, action, _ in self.transfers:
            totals[action] += lines
        return dict(**outcome, physical_peak=self.physical_peak, peak_detail=self.peak_detail,
                    port_lines=dict(totals), service_gate_used=bool(self.rejected_by_service),
                    committed=self.completed_formats)


def compare(block):
    rows = []
    for field in block["profiles"]:
        switch, roots, cap = (field[key] for key in ("switch", "roots", "cap"))
        if cap != ARENA:
            continue
        records = block["records"]
        for plan in (*UNIFORM, *MIXED) if roots == 2 else SHORT_WINDOW:
            original = next(row for row in field["rows"] if tuple(row["plan"]) == plan)
            measured = simulate(records, plan, original["static"], switch, roots, ARENA)
            assert dict(measured, plan=list(plan)) == original
            packets = [row["choices"][form] for row, form in zip(records, plan)]
            packets.extend([RAW] * (len(PICKS) - len(plan)))
            for charge, copied in product((False, True), repeat=2):
                outcome = AlignedTail(packets, plan, switch, roots, charge, copied).execute()
                if not charge:
                    assert all(outcome.get(key) == original.get(key) for key in
                               ("finish", "first_full", "peak", "scalar_ready", "encoded_rows", "committed"))
                rows.append(dict(switch=switch, roots=roots, charge=charge, copied=copied,
                                 static=plan in UNIFORM, plan=plan, **outcome))
    return dict(block=block["block"], cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = ARCHIVE.read_bytes()
    archived = json.loads(gzip.decompress(data))
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(data).hexdigest(),
                                          blocks=[compare(block) for block in archived["blocks"]]),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
