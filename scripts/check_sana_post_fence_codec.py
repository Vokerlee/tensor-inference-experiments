"""Price an exact SANA post-fence codec under the previous request envelope."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sana_post_fence_bursts import CapturedReclaim, REPORTS, run
from residual_layer_placement import ARGUMENT_CAPACITY, ceil_div
from result_port_burst_contract import audit, evaluate, independent_controls, retime
from sana_ordered_consumer import CAPACITY
from sana_retained_qkv import TILE


CODEC = REPORTS / "2026-12-20-sana-repeated-qkv-codec/result.json.gz"
BURSTS = REPORTS / "2026-12-20-sana-post-fence-bursts/bridge64.json.gz"
HEADER = 32
STAGES = 2
MODES = {
    "ideal": (0, 0), "paid": (9, 0), "fallback8": (9, 8),
    "fallback1": (9, 1), "serial_decode": (9, 0),
}


def stream_ticks(rows, wire_rate, argument_rate, raw_bytes, codec_ticks):
    """Two slots each hold a wire record and a decoded row until consumed."""
    read, decoded, writes = [], [], []
    for i, (payload, fallback) in enumerate(rows):
        wire_start = max(read[-1] if read else 0, decoded[i - STAGES] if i >= STAGES else 0)
        read.append(wire_start + ceil_div(payload, wire_rate))
        decode_start = max(read[i], decoded[-1] if decoded else 0, writes[i - STAGES] if i >= STAGES else 0)
        decoded.append(decode_start + (0 if fallback else codec_ticks))
        writes.append(max(decoded[i], writes[-1] if writes else 0) + ceil_div(raw_bytes, argument_rate))
    return writes[-1]


class PackedPlacement(CapturedReclaim):
    def __init__(self, dma, result, rhs, slots, bridge, shape, width, selected, serial_fill, *, size, mode):
        super().__init__(dma, result, rhs, slots, bridge, shape, width, selected, serial_fill)
        self.codec_ticks, fallback_period = MODES[mode]
        self.rates["codec"] = 1
        self.rows = []
        for i in range(TILE):
            fallback = bool(fallback_period and (i + 1) % fallback_period == 0)
            self.rows.append(((self.row_bytes if fallback else size) + HEADER, fallback))
        assert all(size <= self.row_bytes + HEADER for size, _ in self.rows)
        tile_slot = TILE * (self.row_bytes + HEADER)
        self.cache_offsets = {tile: self.result_out + i * tile_slot for i, tile in enumerate(selected)}
        self.cache_end = self.result_out + len(selected) * tile_slot
        assert self.cache_end <= CAPACITY
        self.scratch = 2 * STAGES * (self.row_bytes + HEADER)
        assert self.rhs_stop + self.scratch <= ARGUMENT_CAPACITY
        self.wire_bytes = sum(amount for amount, _ in self.rows)
        self.fill_ticks = (ceil_div(self.tile_bytes, self.rates["dma"])
                           + TILE * self.codec_ticks
                           + sum(ceil_div(payload, self.rates["result"]) for payload, _ in self.rows))
        wire = min(bridge, self.rates["result"])
        argument = self.rates["argument"]
        if mode == "serial_decode":
            self.load_ticks = sum(ceil_div(payload, wire) + self.codec_ticks + ceil_div(self.row_bytes, argument)
                                  for payload, _ in self.rows)
        else:
            self.load_ticks = stream_ticks(self.rows, wire, argument, self.row_bytes, self.codec_ticks)

    def operand_load(self, retained):
        backing = super().operand_load(retained)

        def load(first, last, release):
            tile, offset = divmod(first, TILE)
            assert offset == 0 and last - first == TILE
            if tile not in self.cache_offsets:
                return backing(first, last, release)
            if tile not in self.fills:
                fill = self.add("dma", self.tile_bytes, "qkv_reclaimed_fill", release, ticks=self.fill_ticks)
                self.exclusive_accesses[fill] = ("result", "argument", "codec")
                self.fills[tile] = fill
            fetched = self.add("move", self.tile_bytes, "qkv_reclaimed_load", release, self.fills[tile],
                               ticks=self.load_ticks)
            self.exclusive_accesses[fetched] = ("result", "argument", "codec")
            self.argument_addresses[fetched] = 0, self.tile_bytes
            self.operand_copies.append(([fetched], release, self.tile_bytes))
            self.reads[fetched] = tile
            return fetched, None

        return load

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for tile in self.fills:
            assert self.cache_offsets[tile] + TILE * (self.row_bytes + HEADER) <= self.cache_end


def compare_with_fixed_request_deadline(plans, fallback, old):
    result = evaluate(plans, fallback)
    assert result["period"] == old["period"]
    for case, before in zip(result["cases"], old["cases"], strict=True):
        assert case["duration"] == before["duration"]
        matching = []
        for history, old_history in zip(case["histories"], before["histories"], strict=True):
            assert history["releases"] == old_history["releases"]
            archived = old_history["routes"]["dma"]["request_priority"]
            current = history["routes"]["dma"]["request_priority"]
            assert json.loads(json.dumps(current)) == archived
            control = archived["metrics"]
            choices = {}
            for policy, offset in (("request_priority", None), ("reserve_early", 0)):
                started, finished, grants = retime(plans["packed"], history["releases"], case["duration"], offset)
                wait = audit(plans["packed"], started, finished, grants, history["releases"],
                             result["waiting"], case["duration"])
                metrics = plans["packed"].measure(finished)
                assert metrics["skip"] == history["routes"]["dma"][policy]["metrics"]["skip"]
                choices[policy] = dict(metrics=metrics, wait=wait, admissible=wait <= old["waiting"] and
                                       all(metrics[k] <= control[k] for k in ("skip", "first")))
            matching.append(dict(phase=history["phase"], control=control, choices=choices))
        case["fixed_deadline"] = matching
    packed = plans["packed"].cal
    result["layout"] = dict(result=max(packed.result_base, packed.cache_end),
                            argument=packed.rhs_stop + packed.scratch, scratch=packed.scratch,
                            wire_bytes_per_tile=packed.wire_bytes, paid_fill_ticks=packed.fill_ticks,
                            paid_load_ticks=packed.load_ticks)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    codec_bytes, old_bytes = CODEC.read_bytes(), BURSTS.read_bytes()
    codec = json.loads(gzip.decompress(codec_bytes))["narrow"]
    old_burst = json.loads(gzip.decompress(old_bytes))["burst"]
    fixture = codec["fixture"]
    assert len(fixture) == 12 and all(row["exact_five_reads"] for row in fixture)
    size = max(row["aligned"] for row in fixture)
    assert size == codec["size"] == 1792
    assert stream_ticks([(64, False)] * 4, 64, 64, 64, 1) == 6
    assert stream_ticks([(128, True)] * 4, 64, 64, 128, 9) == 10
    independent_controls()

    def packed(*a):
        return PackedPlacement(*a, size=size, mode=args.mode)

    def compare(plans, fallback):
        return compare_with_fixed_request_deadline(plans, fallback, old_burst)

    result = run(64, packed_factory=packed, burst_evaluator=compare)
    result.update(mode=args.mode, codec_sha256=sha256(codec_bytes).hexdigest(),
                  baseline_burst_sha256=sha256(old_bytes).hexdigest(), fixture=fixture)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
