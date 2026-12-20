"""Price a SANA residual carried across the existing FC2 feedback cuts."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from residual_k_service_calendar import Shape
from residual_layer_placement import BANK_WORD, FP32_WORD
from sana_cohort_qkv_release import RATES, ChainedCalendar, ChainedProjection, actor, phased_tail, realize_fit
from sana_fc2_feedback_precision import (
    BLOCKS, CAPTURE, SHAPE, WINDOW, dot_segment, fetch_tensor, layernorm, load_rows, open_tree, relative,
    replay, residual, round_bf16,
)
from sana_ordered_consumer import REPORTS


COHORT = REPORTS / "2026-12-20-sana-cohort-qkv-release/result.json"
PREVIOUS = REPORTS / "2026-12-20-sana-fc2-feedback-precision/result.json"
TAGGED = REPORTS / "2026-12-20-sana-feedback-exception-budget/result.json"
GEOMETRY = REPORTS / "2026-12-20-sana-feedback-resource-sensitivity/result.json"
CUTS = (8, 16)
LIMIT = 1 / 256


def save_half(values):
    with np.errstate(over="ignore"):
        half = values.astype(np.float16).astype(np.float32)
    finite = np.isfinite(half).reshape(-1, WINDOW).all(axis=1)
    return np.where(finite.repeat(WINDOW).reshape(values.shape), half, values), int(np.count_nonzero(~finite))


def fused(source, skip, gate, w, cut, narrow):
    state = np.zeros_like(skip)
    first = 0
    overflow = 0
    for end in (8 * WINDOW, 16 * WINDOW, SHAPE[1]):
        start = state if first < cut * WINDOW else np.zeros_like(state)
        partial = dot_segment(source, w, first, end, start)
        if end == cut * WINDOW:
            # One FP32 multiply, then one FP32 add, without a division by gate.
            state = skip + gate * partial
        elif end > cut * WINDOW:
            state = state + gate * partial
        else:
            state = partial
        if narrow and end < SHAPE[1]:
            state, fallbacks = save_half(state)
            overflow += fallbacks
        first = end
    return round_bf16(state), overflow


def error_rows(expected, actual):
    ref = layernorm(expected)
    out = layernorm(actual)
    return [dict(residual=relative(y, x), normalized=relative(b, a))
            for x, y, a, b in zip(expected, actual, ref, out, strict=True)]


def numeric():
    payload = (CAPTURE / "report.json.gz").read_bytes()
    archived = json.loads(gzip.decompress(payload))
    prior = json.loads(PREVIOUS.read_bytes())
    url, size, header, descriptors = open_tree(archived["checkpoint"])
    point = {w["block"]: w for w in archived["weights"] if w["block"] in BLOCKS}
    weights, records, receipts = {}, [], []
    for block, entry in point.items():
        w, receipt = fetch_tensor(entry, url, size, header, descriptors)
        weights[block] = w
        receipts.append(receipt)
    for call in archived["calls"]:
        block = call["block"]
        if block not in point:
            continue
        w = weights[block]
        x, skip, gate, native = load_rows(call)
        original = residual(skip, replay(x, w, (), "fp32")[0], gate)
        raw16, history = replay(x, w, CUTS, "fp16")
        half = residual(skip, raw16, gate)
        control = error_rows(original, half)
        observed = next(c for c in prior["results"] if c["arrays_sha256"] == call["arrays_sha256"])
        target = observed["outcomes"]["twice_8_16"]["modes"]["fp16"]
        for a, b in zip(control, target, strict=True):
            assert all(abs(a[k] - b[k]) < 1e-12 for k in a)
        cases = {"raw_fp16": dict(rows=control, fallbacks=sum(sum(h) for h in history))}
        for cut in CUTS:
            for narrow in (False, True):
                updated, count = fused(x, skip, gate, w, cut, narrow)
                label = f'fused_k{cut}_{"fp16" if narrow else "fp32"}'
                cases[label] = dict(rows=error_rows(original, updated), fallbacks=count,
                                    changed_zero_gate=int(np.count_nonzero(updated[:, gate == 0] != skip[:, gate == 0])))
        records.append(dict(block=block, arrays_sha256=call["arrays_sha256"],
                            archived=error_rows(residual(skip, native, gate), original), candidates=cases))
        print("numerical", block, len(records), flush=True)
    assert sum(len(c["candidates"]["raw_fp16"]["rows"]) for c in records) == 64
    return dict(capture_sha256=sha256(payload).hexdigest(), weights=receipts, calls=records)


class ResidualCalendar(ChainedCalendar):
    def __init__(self, quota, narrow, cut=0, control_ticks=0):
        super().__init__(quota, narrow)
        self.cut = cut
        self.control_ticks = control_ticks
        self.skip_reads = defaultdict(list)
        self.skip_overwrite = {}

    def simulate(self, policy, capture_rows=False):
        value = super().simulate(policy, capture_rows)
        return dict(**value, skip_retired_rows=self.skip_retired_rows,
                    first_skip_release=self.first_skip_release, last_skip_release=self.last_skip_release,
                    skip_rows_before_first_tile=self.skip_rows_before_first_tile,
                    skip_slot_alias_rows=self.skip_slot_alias_rows,
                    temporary_reusable_rows=self.temporary_reusable_rows,
                    max_skip_to_raw_ticks=self.max_skip_to_raw_ticks)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        assert self.skip_reads.keys() == self.skip_overwrite.keys()
        releases = {row: max(finished[i] for i in reads) for row, reads in self.skip_reads.items()}
        intervals = [(finished_read, started[self.skip_overwrite[row]]) for row, finished_read in releases.items()]
        assert all(release <= overwrite for release, overwrite in intervals)
        events = sorted(event for release, overwrite in intervals if release < overwrite
                        for event in ((release, 1), (overwrite, -1)))
        live = peak = 0
        for _, change in events:
            live += change
            peak = max(peak, live)
        assert live == 0
        self.skip_slot_alias_rows = len(intervals)
        self.temporary_reusable_rows = peak
        self.max_skip_to_raw_ticks = max(b-a for a, b in intervals)
        self.skip_retired_rows = len(releases)
        self.first_skip_release = min(releases.values())
        self.last_skip_release = max(releases.values())
        self.skip_rows_before_first_tile = sum(t <= self.first_tile_tick for t in releases.values())


class SkipLifetimeProjection(ChainedProjection):
    """Audit the original skip address's next legal same-row writer."""

    def drain(self, row, backing):
        assert not backing
        super().drain(row, backing)
        raw = self.exports[row]
        assert self.cal.tasks[raw][2] == "bridge_raw_store"
        self.cal.skip_overwrite[row] = raw


class ObservedProjection(SkipLifetimeProjection):
    """Trace the old skip lifetime without changing the submitted calendar."""

    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        before = len(self.cal.tasks)
        ends = super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load, reuse_weights=reuse_weights)
        if stop_k == self.shape.k_blocks:
            reads = (i for i in range(before, len(self.cal.tasks)) if self.cal.tasks[i][2] == "skip")
            for row, read in zip(range(first, last), reads, strict=True):
                self.cal.skip_reads[row].append(read)
        return ends


class ResidualProjection(SkipLifetimeProjection):
    """Fold the existing skip at a selected cut and retain the joined value."""

    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        cut = self.cal.cut
        if stop_k < cut:
            return super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                                 reuse_weights=reuse_weights)
        assert not backing and self.spill_limit is None
        rows = last - first
        saved = self.feedback.pop((panel, first)) if start_k else None
        if stop_k == cut and saved is not None:
            self.core = self.cal.add("result", rows * FP32_WORD, "fp32_read", saved, self.core)
        matrix_end, final_predecessor = self.issue_chunk(
            rows, start_k, stop_k, lhs, rhs_load, reuse_weights=reuse_weights,
        )
        stored, consumed = [], []
        for row in range(first, last):
            slot = self.vector_epoch % 2
            free = self.staging_slot[slot]
            if stop_k == cut:
                previous = self.cal.add("dma", BANK_WORD, "skip", free, final_predecessor)
                self.cal.skip_reads[row].append(previous)
            else:
                previous = self.cal.add("result", FP32_WORD, "fp32_read", saved, free, matrix_end)
            cost = 2 + self.cal.control_ticks
            updated = self.cal.add("vector", 2 * BANK_WORD, "partial_gated_update",
                                   previous, matrix_end, ticks=cost)
            consumed.append(updated)
            if stop_k == self.shape.k_blocks:
                write = self.cal.add("result", BANK_WORD, "output_store", updated, self.last_drain)
                self.done[row, panel] = write
                if panel + 1 == self.shape.panels:
                    self.drain(row, backing)
            else:
                write = self.cal.add("result", FP32_WORD, "fp32_write", updated, self.last_drain)
            stored.append(write)
            self.staging_slot[slot] = write
            self.vector_epoch += 1
        self.core = self.cal.join(*consumed)
        if stop_k < self.shape.k_blocks:
            self.feedback[panel, first] = self.cal.join(*stored)
        return matrix_end, final_predecessor


def calendars(cohort, resource, tagged):
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    assert raw.span == 8 and raw.rows == 512
    tail = phased_tail(shape, cohort["receivers"], dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    sanity = []
    output = []
    for early in (False, True):
        for cut in CUTS:
            for extra in (0, 1):
                cal = ResidualCalendar(2, True, cut, extra)
                case = realize_fit(shape, (raw, None, 0), "paid_512", True, 2, True,
                                   early, tail, cal, ResidualProjection, recycle=early)
                assert all(x["skip_retired_rows"] == shape.rows for x in case["schedules"])
                output.append(dict(cut=cut, extra=extra, **case))
                print("calendar", cut, early, extra, case["best"]["qk_export"], flush=True)
        reference = next(c for c in cohort["cases"] if c["label"] == "paid_512"
                         and c["quota"] == 2 and c["traffic"].get("retained_norm_store", 0) > 0
                         and bool(c["early_group"]) == early and c["recycle"] == early)
        base_calendar = ResidualCalendar(2, True)
        replayed = realize_fit(shape, (raw, None, 0), "paid_512", True, 2, True,
                               early, tail, base_calendar, ObservedProjection, recycle=early)
        for actual, expected in zip(replayed["schedules"], reference["schedules"], strict=True):
            assert {k: actual[k] for k in expected} == expected
        for candidate in output:
            if bool(candidate["early_group"]) != early:
                continue
            for key in ("skip", "lhs", "rhs", "rhs_program", "issue", "fp32_read", "fp32_write",
                        "qkv_lhs", "qkv_rhs", "output_store"):
                assert candidate["traffic"][key] == reference["traffic"][key]
        sanity.append(replayed)
    summary = []
    for deadline in (650000, 800000, 900000, None):
        def winner(cases):
            available = [dict(cut=c.get("cut"), extra=c.get("extra"), **s)
                         for c in cases for s in c["schedules"] if deadline is None or s["first_qkv_tile"] <= deadline]
            return min(available, key=lambda x: x["qk_export"], default=None)
        prior = next(x for x in tagged["first_tile_deadlines"] if x["deadline"] == deadline)
        safe_local = next(x["best"] for x in prior["modes"] if x["place"] == "local" and x["detector"] == 1)
        summary.append(dict(deadline=deadline, fused=winner(output), fixed_fp16=winner(sanity),
                            local_guard=safe_local, exact=prior["exact"]))
    return dict(cases=output, controls=sanity, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = (COHORT, GEOMETRY, TAGGED, PREVIOUS)
    data = [path.read_bytes() for path in inputs]
    result = dict(inputs={path.parent.name: sha256(blob).hexdigest() for path, blob in zip(inputs, data, strict=True)},
                  numerics=numeric(), timing=calendars(*(json.loads(blob) for blob in data[:3])))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
