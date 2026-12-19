"""Replay shared RAW tails of exact FP32 recurrent accumulator slabs."""

import argparse
from collections import Counter
import hashlib
import heapq
from pathlib import Path

import numpy as np

from audit_quad_accumulator import exact, load_arrays, read_report
from experiment_evidence import save_report, source_provenance
from quad_accumulator_storage import QuadStore, RAW


ROOT = Path(__file__).resolve().parents[1]
WORD_BYTES = 512
CONTROL_BYTES = 16


class PooledStore(QuadStore):
    """Reuse the existing codec with a three-word bank and separate tail locations.

    The one-slab scratch models the codec interface and is never long-lived
    state. An existing RAW tail is released only after its feedback read.
    An exhausted local pool sends the fourth word to backing storage.
    """

    def __init__(self, panels, slots):
        super().__init__(1)
        self.base = np.empty((panels, 3, 128), dtype=np.uint32)
        self.headers = np.empty((panels, CONTROL_BYTES), dtype=np.uint8)
        self.tails = np.empty((slots, 128), dtype=np.uint32)
        self.free = list(range(slots))
        self.owners = {}
        self.backing = {}
        self.counts = Counter()
        self.peak_raw = 0
        self.peak_backing = 0

    def write(self, panel, values, exponents):
        words = super().store(0, values, exponents)
        self.base[panel] = self.words[0, :3]
        self.headers[panel] = self.control[0]
        self.counts["feedback_writes"] += 1
        self.counts["local_data_writes"] += 3
        if words == 4:
            if self.free:
                slot = heapq.heappop(self.free)
                self.owners[panel] = slot
                self.tails[slot] = self.words[0, 3]
                self.counts["local_data_writes"] += 1
            else:
                self.backing[panel] = self.words[0, 3].copy()
                self.counts["backing_writes"] += 1
                self.peak_backing = max(self.peak_backing, len(self.backing))
            self.peak_raw = max(self.peak_raw, len(self.owners) + len(self.backing))
        return words

    def consume(self, panel):
        self.words[0, :3] = self.base[panel]
        self.control[0] = self.headers[panel]
        self.counts["feedback_reads"] += 1
        self.counts["local_data_reads"] += 3
        if self.control[0, 0] == RAW:
            if panel in self.owners:
                slot = self.owners.pop(panel)
                self.words[0, 3] = self.tails[slot]
                heapq.heappush(self.free, slot)
                self.counts["local_data_reads"] += 1
            else:
                self.words[0, 3] = self.backing.pop(panel)
                self.counts["backing_reads"] += 1
        return super().load(0)


def replay(scaled, grid, trace, phases, slots):
    groups, panels = trace["written_words"].shape
    order = sorted((group + phase, panel, group)
                   for panel, phase in enumerate(phases)
                   for group in range(groups))
    state = PooledStore(panels, slots)
    ordered_reference = np.zeros((4, panels, 128), dtype=np.float32)
    result = np.empty_like(ordered_reference)
    live_raw = np.zeros(panels, dtype=bool)
    peak_overlap = 0
    for _, panel, group in order:
        column = slice(128 * panel, 128 * (panel + 1))
        if group:
            old, ell, words = state.consume(panel)
            exact(old, ordered_reference[:, panel])
            exact(ell, grid[group - 1, :, panel])
            if words != trace["written_words"][group - 1, panel]:
                raise ValueError("stored mode differs from the archive")
        else:
            old = np.zeros((4, 128), dtype=np.float32)
        partial = scaled[:, group, column]
        updated = old + partial
        ordered_reference[:, panel] += partial
        exact(updated, ordered_reference[:, panel])
        if group + 1 == groups:
            result[:, panel] = updated
            live_raw[panel] = False
        else:
            words = state.write(panel, updated, grid[group, :, panel])
            if words != trace["written_words"][group, panel]:
                raise ValueError("encoded mode differs from the archive")
            live_raw[panel] = words == 4
        peak_overlap = max(peak_overlap, int(live_raw.sum()))
    exact(result.reshape(4, -1), trace["final_fp32"])
    if state.peak_raw != peak_overlap or state.owners or state.backing:
        raise ValueError("RAW ownership count or terminal release mismatch")
    if len(state.free) != slots:
        raise ValueError("lost shared slot")
    counts = dict(state.counts)
    counts["backing_reads"] = state.counts["backing_reads"]
    counts["backing_writes"] = state.counts["backing_writes"]
    if counts["backing_reads"] != counts["backing_writes"]:
        raise ValueError("unbalanced backing traffic")
    local_capacity = (panels * 3 + slots) * WORD_BYTES + panels * CONTROL_BYTES
    # Slot identifiers fit in the reserved seven header bytes for this geometry.
    bitmap = (slots + 7) // 8
    return dict(peak_raw=peak_overlap, slots=slots, local_bytes=local_capacity + bitmap,
                max_backing_bytes=WORD_BYTES * state.peak_backing,
                logical_rounds=order[-1][0] + 1, **counts)


def compare(parent, evidence, output):
    original, parent_sha = read_report(parent)
    archive, archive_sha = read_report(evidence)
    if parent_sha != archive["parent_report_sha256"]:
        raise ValueError("wrong arithmetic parent")
    rows = []
    for record in archive["calls"]:
        call = original["calls"][record["call"]]
        with load_arrays(evidence, record) as stored:
            trace = {key: stored[key] for key in
                     ("written_words", "selected_exponent", "final_fp32")}
        if call["arrays_sha256"] != record["parent_arrays_sha256"]:
            raise ValueError("wrong partials for this case")
        with load_arrays(parent, call) as source:
            scaled = source[record["rounding"] + "_scaled_partials"]
        if record["control"] != "original":
            scaled = scaled * np.float32(1.1)
        groups, panels = trace["written_words"].shape
        raw = trace["written_words"][:-1] == 4
        traffic = int(trace["written_words"][:-1].sum())
        static_tails = int(raw.any(axis=0).sum())
        phase_plans = {"aligned": [0] * panels,
                       "staggered": [panel % 4 for panel in range(panels)]}
        for name, phases in phase_plans.items():
            maximal = replay(scaled, trace["selected_exponent"], trace, phases, panels)
            if maximal["backing_writes"] or maximal["local_data_reads"] != traffic:
                raise ValueError("unbounded pool does not match fixed-address traffic")
            peak = maximal["peak_raw"]
            exact_capacity = replay(scaled, trace["selected_exponent"], trace, phases, peak)
            bounded = replay(scaled, trace["selected_exponent"], trace, phases, max(0, peak - 1))
            if exact_capacity["backing_writes"] or (peak and not bounded["backing_writes"]):
                raise ValueError("peak overlap did not separate exact admission capacities")
            rows.append(dict(case=record["arrays"], schedule=name, panels=panels,
                             groups=groups, raw_epochs=int(raw.sum()),
                             static_tail_slots=static_tails,
                             all_fp32_bytes=panels * 4 * WORD_BYTES,
                             fixed_codec_bytes=panels * (4 * WORD_BYTES + CONTROL_BYTES),
                             final_bits_sha256=hashlib.sha256(trace["final_fp32"].tobytes()).hexdigest(),
                             exact_capacity=exact_capacity, one_slot_less=bounded))
    provenance = source_provenance(ROOT, (Path(__file__).name, "quad_accumulator_storage.py",
                                        "fp32_lattice_codec.py", "audit_quad_accumulator.py"))
    output.mkdir(parents=True, exist_ok=False)
    save_report(output / "report.json", dict(status="complete", **provenance,
                parent_report_sha256=parent_sha, archive_report_sha256=archive_sha, cases=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.parent, args.evidence, args.output)


if __name__ == "__main__":
    main()
