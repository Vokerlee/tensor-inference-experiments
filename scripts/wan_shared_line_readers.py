"""Price exact packed lines shared by multiple Wan matrix readers."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from replay_wan_retained_packets import cases
from retained_bf16_packet import decode, encode_exponent
from wan_subframe_last_read import CHUNK, FRAMES, INPUT_PORT, PARTS, ROOT, Model, Scenario


LINE = 256
DIRECTORY = 256
PACKETS_PER_PART = 3
PARENT = ROOT / "reports/statistics/2026-12-20-wan-subframe-last-read/result.json"
SCENARIOS = (
    Scenario(640, 48, 12 * 1024, 128),
    Scenario(640, 128, 12 * 1024, 128),
    Scenario(640, 128, 16 * 1024, 128),
)


@dataclass(frozen=True)
class Segment:
    frame: int
    part: int
    begin: int
    end: int

    @property
    def lines(self):
        return {(self.frame, i) for i in range(self.begin // LINE, (self.end + LINE - 1) // LINE)}


def align(size):
    return (size + LINE - 1) // LINE * LINE


def collect_payloads():
    pending = {}
    saved = []
    for (call, pair, position), history in cases():
        key = call, position
        if pair == 0:
            pending[key] = history
            continue
        first = pending.pop(key)
        assert first[2:] == history[:2]
        frames = first + history[2:]
        lengths = []
        packets = []
        for frame in frames:
            encoded = [encode_exponent(packet) for packet in frame]
            assert all(tuple(raw) == decode(record) for raw, record in zip(frame, encoded, strict=True))
            packed = tuple(tuple(map(len, encoded[i:i+PACKETS_PER_PART]))
                           for i in range(0, len(frame), PACKETS_PER_PART))
            packets.extend(packed)
            lengths.append(tuple(map(sum, packed)))
        assert len(frames) == FRAMES and all(len(row) == PARTS for row in lengths)
        saved.append(dict(call=call, position=position, sizes=lengths, packets=packets))
    assert not pending and len(saved) == 6
    return saved


def placement(sizes, selected, packed_kind):
    if packed_kind == "peers":
        addresses = {}
        for part in range(PARTS):
            offset = 0
            for frame, row in enumerate(sizes):
                if (frame, part) in selected:
                    size = row[part]
                    addresses[frame * PARTS + part] = Segment(FRAMES + part, part, offset, offset + size)
                    offset += size
        return addresses
    addresses = {}
    for frame, row in enumerate(sizes):
        offset = 0
        for part, size in enumerate(row):
            if (frame, part) in selected:
                segment = Segment(frame, part, offset, offset + size)
                addresses[frame * PARTS + part] = segment
                offset = segment.end if packed_kind == "shared" else align(segment.end)
    return addresses


class SharedModel(Model):
    def __init__(self, route, setting, sample, selected, kind):
        super().__init__(route, setting, split=True)
        self.streaming = kind.endswith("_stream")
        order = kind.removesuffix("_stream")
        self.segments = placement(sample["sizes"], selected, order) if kind != "backing" else {}
        self.backing = {frame * PARTS + part for frame, part in selected} if kind == "backing" else set()
        self.kind = kind
        self.touched = {source: segment.lines for source, segment in self.segments.items()}
        self.packet_writes = {}
        if self.streaming:
            for src, record in self.segments.items():
                offset = record.begin
                count = 0
                for length in sample["packets"][src]:
                    count += (offset + length + LINE - 1) // LINE - offset // LINE
                    offset += length
                assert offset == record.end
                self.packet_writes[src] = count
        self.open_lines = {}
        for src, lines in self.touched.items():
            for line in lines:
                self.open_lines[line] = max(src, self.open_lines.get(line, -1)) + 1

    @lru_cache(maxsize=131072)
    def packed_lines(self, admitted, done):
        lines = set()
        for src, touched in self.touched.items():
            if src < admitted and any(done[i] <= src % PARTS for i in self.readers[src // PARTS]):
                lines.update(touched)
            if src < admitted:
                # A partially written line remains allocated through its
                # final append, even if its arrived portion has no reader.
                lines.update(line for line in touched if self.open_lines[line] > admitted)
        return frozenset(lines)

    def source_live(self, admitted, done):
        raw = sum(CHUNK for src in range(admitted)
                  if src not in self.segments and src not in self.backing
                  and any(done[i] <= src % PARTS for i in self.readers[src // PARTS]))
        return raw + LINE * len(self.packed_lines(admitted, done)) + (DIRECTORY if self.segments else 0)

    @lru_cache(maxsize=256)
    def source_read_ticks(self, job, begin, end):
        lines = set()
        ticks = 0
        for frame in job.frames:
            for part in range(begin, end):
                source = frame * PARTS + part
                if source in self.touched:
                    lines.update(self.touched[source])
                    ticks += PACKETS_PER_PART
                else:
                    ticks += CHUNK // self.scenario.read
                    if source in self.backing:
                        ticks += CHUNK // INPUT_PORT
        return ticks + len(lines) * LINE // self.scenario.read

    def intake(self, admitted, done, live):
        raw = self.arrivals[admitted] + CHUNK // INPUT_PORT
        if admitted in self.backing:
            # Streaming backing admits with the same port occupancy and
            # the already reserved packet scratch, without a resident frame.
            return raw, live
        if admitted not in self.touched:
            return raw, live + CHUNK
        owned = self.packed_lines(admitted, done)
        new_lines = len(self.touched[admitted] - owned)
        writes = self.packet_writes[admitted] if self.streaming else len(self.touched[admitted])
        added_service = CHUNK // self.scenario.read + PACKETS_PER_PART + writes * LINE // INPUT_PORT
        staged = 0 if self.streaming else CHUNK
        return raw + added_service, live + staged + new_lines * LINE


def compare(captures):
    data = json.loads(PARENT.read_bytes())
    summary = []
    cached = {}
    for sample in captures:
        for route in ("direct", "winograd"):
            for setting in SCENARIOS:
                archived = next((row for row in data["results"]
                                 if row["route"] == route and row["scenario"] == vars(setting)), None)
                key = (route, setting, (), ())
                if key not in cached:
                    raw = Model(route, setting, split=True)
                    cached[key] = raw.solve()
                    raw.live.cache_clear()
                raw_answer = cached[key]
                if archived:
                    expected = next(row for row in archived["comparison"]
                                    if row["split"] and row["feedback"] and not row["programs"])
                    assert raw_answer["feasible"] == expected["feasible"]
                    assert raw_answer.get("finish") == expected.get("finish")
                alternatives = []
                for frame_set in ((2,), (3,), (2, 3)):
                    for parts in ((2,), (0, 1, 2)):
                        selected = {(frame, p) for frame in frame_set for p in parts}
                        kinds = ("isolated", "shared", "backing")
                        if len(frame_set) == 2:
                            kinds += ("peers",)
                        if route == "winograd" and setting.capacity == 12288 and setting.separation == 128:
                            kinds += ("isolated_stream", "shared_stream")
                            if len(frame_set) == 2:
                                kinds += ("peers_stream",)
                        for kind in kinds:
                            instance = SharedModel(route, setting, sample, selected, kind)
                            signature = tuple((source, tuple(sorted(lines)))
                                              for source, lines in instance.touched.items())
                            key = (route, setting, signature, tuple(sorted(instance.backing)),
                                   tuple(instance.packet_writes.items()))
                            if key not in cached:
                                cached[key] = instance.solve()
                                instance.live.cache_clear()
                                instance.packed_lines.cache_clear()
                                instance.source_read_ticks.cache_clear()
                            result = cached[key]
                            alternatives.append(dict(kind=kind, frames=frame_set, parts=parts, **result))
                winners = {kind: min((r for r in alternatives if r["kind"] == kind and r["feasible"]),
                                     key=lambda r: (r["finish"], r["peak"]), default=None)
                           for kind in ("isolated", "shared", "peers", "backing", "isolated_stream", "shared_stream", "peers_stream")}
                summary.append(dict(call=sample["call"], position=sample["position"], route=route,
                                    scenario=vars(setting), raw=raw_answer, best=winners, alternatives=alternatives))
                print(sample["call"], sample["position"], route, setting.capacity, setting.separation,
                      raw_answer.get("finish"), [(k, r and r["finish"]) for k, r in winners.items()], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    captures = collect_payloads()
    output = dict(status="complete", previous_sha256=sha256(PARENT.read_bytes()).hexdigest(),
                  captures=captures, result=compare(captures))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
