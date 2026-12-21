"""Price exact packed GRN inputs and decode scheduling at the reciprocal barrier."""

import argparse
import gzip
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bf16_exponent_storage import decode_stream, encode_stream
from bf16_quantizer_storage import bf16_bits
from grn_shared_producer_service import HEAD, HEAD_BYTES, K, PICKS, TAIL_BYTES, ProducerReplay
from grn_signed_statistic_update import CAPTURE, ROOT, bf16, load_array


CAPS = (40 * 1024, 44 * 1024, 48 * 1024)
RECORD = 2
ENCODER_LANES = 128
PORT = 256
ROW_BYTES = HEAD_BYTES + TAIL_BYTES
PRIOR = ROOT / "reports/statistics/2026-12-20-grn-shared-producer/result.json"


def align(size, width):
    return -(-size // width) * width


def records(block, alignment):
    name = f"stages.0.blocks.{block}.mlp.grn"
    blob = (CAPTURE / (name + ".npz")).read_bytes()
    with ZipFile(CAPTURE / (name + ".npz")) as handle:
        shape, source = load_array(handle, "source", "<f4")
    assert shape == (1, 56, 56, K)
    samples = np.asarray(source, dtype=np.float32).reshape(-1, K)[list(PICKS)]
    rows = np.array([bf16(float(value)) for value in samples.flat], dtype=np.float32).reshape(samples.shape)
    sizes, coded = [], []
    for slab in (rows[:, :HEAD], rows[:, HEAD:]):
        width = slab.shape[1]
        for row in slab:
            row = row.reshape(1, width)
            record = encode_stream(row, group=32)
            decoded = decode_stream(record)
            assert np.array_equal(bf16_bits(decoded), bf16_bits(row))
            compressed_size = align(record.payload_bytes, alignment)
            raw = row.shape[1] * 2
            sizes.append(min(compressed_size, raw))
            coded.append(compressed_size < raw)
    return sizes, coded, sha256(blob).hexdigest()


class LosslessReplay(ProducerReplay):
    """Reuse the submitted arithmetic schedule and change only exact source storage."""

    def __init__(self, sizes, coded, mode, switch, roots, charge, spill=0, backing=32,
                 mask=None, spill_indices=None, prefetch_raw=False):
        samples = len(sizes) // 2
        super().__init__([(HEAD_BYTES, "raw-bf16")] * samples, True, switch, "producer", 0,
                         "tail", roots, False)
        raw_sizes = [HEAD_BYTES] * samples + [TAIL_BYTES] * samples
        self.encode = list(mask) if mask is not None else [mode != "raw"] * len(sizes)
        self.coded = [present and selected for present, selected in zip(coded, self.encode, strict=True)]
        self.active_sizes = [size if present else raw for size, present, raw in
                             zip(sizes, self.coded, raw_sizes, strict=True)]
        self.mode_name = mode
        self.backing = backing
        self.spill = spill
        self.backed = {phase * samples + row for phase in (0, 1)
                       for row in range(samples - spill, samples)}
        if spill_indices is not None:
            self.backed = set(spill_indices)
        for index in self.backed:
            self.active_sizes[index] = 0
            self.coded[index] = False
        self.dense = mode.startswith("dense")
        self.prefetch = prefetch_raw or mode in ("early", "dense-early", "selective-early", "selective-inplace")
        self.prefill_alias = prefetch_raw or mode == "selective-inplace"
        self.selective = mode.startswith("selective")
        self.dense |= self.selective
        packed = [size if present or not self.selective else 0
                  for size, present in zip(self.active_sizes, self.coded, strict=True)]
        raw = [size if self.selective and not present else 0
               for size, present in zip(self.active_sizes, self.coded, strict=True)]
        self.offsets = (tuple(accumulate(packed[:samples], initial=0)),
                        tuple(accumulate(packed[samples:], initial=0)))
        self.raw_offsets = (tuple(accumulate(raw[:samples], initial=0)),
                            tuple(accumulate(raw[samples:], initial=0)))
        self.charge = charge
        self.decoded_first = False
        self.early_buffer = 0
        self.directory = len(sizes) * RECORD if mode != "raw" else 0
        self.highest_stored = 0

    def storage(self, seen):
        if not self.dense:
            future = self.active_sizes[self.seen] if self.seen < seen else 0
            return self.used + future
        retired = self.stats["final_issues"] // 3
        live = 0
        for phase, offsets in enumerate(self.offsets):
            received = max(0, min(self.rows, seen - phase * self.rows))
            if received > retired:
                first, last = offsets[retired], offsets[received]
                if last > first:
                    live += align(last, 32) - (first // 32) * 32
                live += self.raw_offsets[phase][received] - self.raw_offsets[phase][retired]
        return live

    def observe_arena(self):
        super().observe_arena()
        pending_output = 512 if self.matrix and self.matrix[1].startswith("final-") else 0
        retained = self.storage(self.seen) + self.directory
        staging = 64 if self.dense else 0
        live = (self.storage(self.seen + (self.source == "activation")) + self.directory + staging
                + self.normalize_bytes + self.output_bytes + pending_output)
        if self.source:
            live += 6 * self.source_width()
        live += self.early_buffer
        if self.mode_name == "separate" and self.vector and self.vector[1] == "normal":
            live += ROW_BYTES
        self.arena_peak = max(live, self.arena_peak)
        self.highest_stored = max(self.highest_stored, retained)

    def source_gelu(self, tick):
        if self.source != "activation-ready" or self.vector is not None:
            return
        width = self.source_width()
        super().source_gelu(tick)
        end, action, row = self.vector
        encode = -(-width // ENCODER_LANES) if self.encode[self.seen] else 0
        if self.seen in self.backed:
            write = -(-(2 * width) // self.backing)
        else:
            write = -(-self.active_sizes[self.seen] // PORT)
        append = self.dense and (not self.selective or self.coded[self.seen])
        extra = (encode + write + append) if self.charge else 0
        self.stats["encoded_wait_ticks"] += extra
        self.stats["vector_ticks"] += extra
        self.vector = end + extra, action, row

    def finish_source(self, tick):
        index = self.seen
        super().finish_source(tick)
        row = index % self.rows
        packed = self.active_sizes[index]
        region = self.head if index < self.rows else self.tail
        self.used += packed - region[row]
        self.stats["ingress_write_bytes"] += packed - region[row]
        region[row] = packed

    def decode_cycles(self, row):
        if not self.charge:
            return 0
        cycles = 0
        for phase, offsets in enumerate(self.offsets):
            size = self.active_sizes[row + phase * self.rows]
            if row + phase * self.rows in self.backed:
                size = HEAD_BYTES if phase == 0 else TAIL_BYTES
                cycles += -(-size // self.backing)
                continue
            if self.dense and (not self.selective or self.coded[row + phase * self.rows]):
                size = align(offsets[row + 1], 32) - (offsets[row] // 32) * 32
            cycles += -(-size // PORT)
        if self.mode_name != "raw":
            if self.coded[row]:
                cycles += -(-HEAD // ENCODER_LANES)
            if self.coded[row + self.rows]:
                cycles += -(-(K - HEAD) // ENCODER_LANES)
        if self.mode_name == "separate":
            cycles += -(-ROW_BYTES // PORT)
        return cycles

    def start_receiver(self, tick):
        if (self.prefetch and self.scalar_ready and not self.decoded_first
                and self.vector is None and tick < self.scalar_ready):
            work = max(1, self.decode_cycles(0))
            if tick + work <= self.scalar_ready:
                self.early_buffer = ROW_BYTES
                self.stats["decode_ticks"] += work
                super().vector_start(tick, "early_decode", 0, work * self.lanes)
                return
        super().start_receiver(tick)

    def vector_start(self, tick, action, row, work):
        if action == "normal" and self.decoded_first and row == 0 and self.prefill_alias:
            assert self.normalize_bytes == self.early_buffer == ROW_BYTES
            self.early_buffer = 0
        if action == "normal" and not (self.decoded_first and row == 0):
            cycles = self.decode_cycles(row)
            self.stats["decode_ticks"] += cycles
            work += cycles * self.lanes
        super().vector_start(tick, action, row, work)

    def finish_vector(self, tick):
        _, action, row = self.vector
        if action == "early_decode":
            self.decoded_first = True
            self.vector = None
            return
        super().finish_vector(tick)
        if action == "normal" and row == 0:
            self.early_buffer = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = json.loads(PRIOR.read_bytes())
    traces = []
    for block, alignment in product(range(3), (1, 32, 256)):
        sizes, coded, digest = records(block, alignment)
        name = f"stages.0.blocks.{block}.mlp.grn.npz"
        path = (CAPTURE / name).relative_to(ROOT).as_posix()
        assert digest == archive["numerical"][block]["hashes"][path]
        options = {}
        modes = ("raw", "packed", "separate", "early") if alignment != 1 else ("dense", "dense-early")
        for mode, roots, charge in product(modes, (2, 8), (False, True)):
            if not charge and mode in ("separate", "early", "dense-early"):
                continue
            model = LosslessReplay(sizes, coded, mode, 8, roots, charge)
            run = model.execute()
            if mode == "raw" and not charge:
                ref = next(x for x in archive["cases"] if x["block"] == block
                           and x["roots_per_tick"] == roots and x["shared_matrix"]
                           and x["switch_ticks"] == 8 and x["priority"] == "producer"
                           and x["attempt_budget"] == 0 and x["window"] == "tail"
                           and x["representation"] == "compact")
                assert all(run[key] == ref[key] for key in ("finish", "first_full", "scalar_ready"))
            options[f"{mode}/{roots}/{int(charge)}"] = dict(**run, retained_peak=model.highest_stored,
                                                          caps=[cap for cap in CAPS if run["peak"] <= cap],
                                                          early_decode=model.decoded_first)
        spill_controls = []
        if alignment == 32:
            for roots, count, rate in product((2, 8), (4, 8, 10, 12, 16), (32, 256)):
                model = LosslessReplay(sizes, coded, "raw", 8, roots, True, spill=count, backing=rate)
                run = model.execute()
                spill_controls.append(dict(roots=roots, rows_spilled=count, bytes_round_trip=2 * count * ROW_BYTES,
                                           backing_B_per_tick=rate, **run))
        traces.append(dict(block=block, alignment=alignment, capture_sha256=digest, sizes=sizes,
                           encoded=sum(coded), traces=options, spill_controls=spill_controls))
    args.output.write_text(json.dumps(dict(cases=traces), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
