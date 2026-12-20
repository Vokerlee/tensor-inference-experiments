"""Replay in-order SANA feedback with bounded causal exception packets."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import CONTEXT_ROWS, Calendar, Shape
from residual_layer_placement import BANK_WORD, FP32_WORD, ceil_div
from sana_feedback_exception_budget import (
    ARCHIVE, CAPACITY, DEADLINES, QUOTA, RATES, ChainedCalendar, TaggedCalendar, TaggedProjection,
    actor, phased_tail, realize_fit, tagged_plan,
)
from sana_ordered_consumer import REPORTS


CONTROL = REPORTS / "2026-12-20-sana-feedback-exception-budget" / "result.json"


@dataclass
class Packet:
    slot: int
    words: int = 0
    ready: int | None = None
    load: int | None = None
    remaining: int = 0
    release: int | None = None


class PacketCalendar(TaggedCalendar):
    """Emit packets on capacity or span end, using tags produced by ordered saves."""

    def __init__(self, wide, capacity, read_slots, groups_per_span):
        super().__init__(wide, "global", 1)
        self.capacity = capacity
        self.groups_per_span = groups_per_span
        self.read_slots = read_slots
        self.write_free = None
        self.readers = [None] * read_slots
        self.packet = None
        self.packet_count = 0
        self.groups_written = 0
        self.groups = {}
        self.audit_spans = []

    def flush(self):
        packet = self.packet
        amount = packet.words * FP32_WORD
        self.write_free = Calendar.add(self, "result", amount, "packet_write_drain", packet.ready)
        self.write_free = Calendar.add(self, "dma", amount, "fp32_write_global", self.write_free)
        packet.ready = self.write_free
        packet.remaining = packet.words
        self.packet = None

    def stage(self, words, checked):
        segments = []
        stored = []
        while words:
            if self.packet is None:
                self.packet = Packet(self.packet_count % self.read_slots, ready=self.write_free)
                self.packet_count += 1
            packet = self.packet
            count = min(self.capacity - packet.words, words)
            packet.ready = Calendar.add(self, "result", count * FP32_WORD, "packet_write_fill",
                                        checked, packet.ready)
            stored.append(packet.ready)
            segments.append((packet, count))
            packet.words += count
            words -= count
            if packet.words == self.capacity:
                self.flush()
        return segments, stored

    def load(self, packet, count, tagged, core_ready):
        if packet.load is None:
            previous = self.readers[packet.slot]
            assert previous is None or previous.remaining == 0
            released = None if previous is None else previous.release
            amount = packet.words * FP32_WORD
            fetched = Calendar.add(self, "dma", amount, "fp32_read_global", packet.ready, released)
            packet.load = Calendar.add(self, "result", amount, "packet_read_fill", fetched)
            self.readers[packet.slot] = packet
            self.audit_spans.append((fetched, packet))
        consumed = Calendar.add(self, "result", count * FP32_WORD, "packet_read_drain",
                                packet.load, tagged, core_ready, packet.release)
        packet.release = consumed
        packet.remaining -= count
        assert packet.remaining >= 0
        return consumed

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super(ChainedCalendar, self).add
        if kind not in ("fp32_read", "fp32_write"):
            return add(resource, amount, kind, *dependencies, ticks=ticks)
        assert not self.external_words and resource == "result"
        assert not amount % FP32_WORD and ticks is None
        narrow = amount // FP32_WORD - self.wide_words

        if kind == "fp32_write":
            checked = add("result", 0, "fp16_range_check", *dependencies, ticks=amount // FP32_WORD)
            local = add("result", narrow * BANK_WORD, kind, checked, ticks=2 * narrow)
            segments, stored = self.stage(self.wide_words, checked)
            self.groups_written += 1
            if self.groups_written % self.groups_per_span == 0 and self.packet is not None:
                self.flush()
            tag = add("result", BANK_WORD, "feedback_tag_write", local, *stored)
            if segments:
                self.groups[tag] = segments
            return tag

        save, core_ready = dependencies
        tagged = add("result", BANK_WORD, "feedback_tag_read", save, core_ready)
        local = add("result", narrow * BANK_WORD, kind, tagged, ticks=2 * narrow)
        segments = self.groups.pop(save, ())
        assert sum(count for _, count in segments) == self.wide_words
        return self.join(local, *(self.load(packet, count, tagged, core_ready) for packet, count in segments))

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        assert self.packet is None and not self.groups
        per_slot = [0] * self.read_slots
        for start, packet in self.audit_spans:
            assert packet.remaining == 0 and 0 < packet.words <= self.capacity
            assert started[start] >= per_slot[packet.slot]
            per_slot[packet.slot] = finished[packet.release]


def report(archive, control, resource):
    shape = Shape(**resource["shape"])
    raw = actor(next(c["plan"] for c in archive["cases"] if c["label"] == "paid_512"))
    groups_per_span = ceil_div(raw.rows, CONTEXT_ROWS) * shape.panels
    tail = phased_tail(shape, archive["receivers"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    cases = []
    for count in (64, 256, 512):
        base, _, spill = tagged_plan(shape, raw, count, "global")
        assert spill > 0
        for packet_words, read_slots in ((8, 1), (8, 2), (32, 1), (32, 2), (64, 2)):
            scratch = (1 + read_slots) * packet_words * FP32_WORD
            fit = replace(base, result_bytes=base.result_bytes - FP32_WORD + scratch), None, spill
            for early in (False, True):
                cal = PacketCalendar(count, packet_words, read_slots, groups_per_span)
                result = realize_fit(shape, fit, "paid_512", True, QUOTA, True, early, tail,
                                     cal, TaggedProjection, recycle=early)
                traffic = result["traffic"]
                for key in ("packet_write_fill", "packet_write_drain", "packet_read_fill", "packet_read_drain"):
                    assert traffic[key] * 2 == spill
                cases.append(dict(**result, wide=count, packet_words=packet_words,
                                  read_slots=read_slots, packets=cal.packet_count, scratch=scratch))
        print(count, len(cases), flush=True)

    controls = []
    for count in (64, 256, 512):
        eligible = [c for c in control["cases"] if c["wide"] == count and c["detector"] == 1]
        for deadline, frontier in zip(DEADLINES, control["first_tile_deadlines"], strict=True):
            def select(rows):
                schedules = (dict(schedule, packet_words=c.get("packet_words"), read_slots=c.get("read_slots"),
                                  retained=c["retained"])
                             for c in rows for schedule in c["schedules"]
                             if deadline is None or schedule["first_qkv_tile"] <= deadline)
                return min(schedules, key=lambda row: row["qk_export"], default=None)

            controls.append(dict(wide=count, deadline=deadline, exact=frontier["exact"],
                                 local=select(c for c in eligible if c["place"] == "local"),
                                 spread=select(c for c in eligible if c["place"] == "global"
                                               and c["placement"] == "spread"),
                                 clustered=select(c for c in eligible if c["place"] == "global"
                                                  and c["placement"] == "clustered"),
                                 fifo=select(c for c in cases if c["wide"] == count)))
    return dict(capacity=CAPACITY, rates=RATES, groups_per_span=groups_per_span, comparisons=controls, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resource = REPORTS / "2026-12-20-sana-feedback-resource-sensitivity" / "result.json"
    files = [path.read_bytes() for path in (ARCHIVE, CONTROL, resource)]
    result = report(*(json.loads(data) for data in files))
    result["input_sha256"] = [sha256(data).hexdigest() for data in files]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
