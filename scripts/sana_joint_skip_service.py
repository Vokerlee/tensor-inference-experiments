"""Price paired skip choices on the same SANA feedback schedule."""

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from sana_feedback_format_service import (
    ARCHIVE, CUTOFF, GEOMETRY, GROUP, LINE, QUOTA, RATES, SECTOR, PackedCalendar, PackedProjection, Shape, actor,
    group_bytes, phased_tail, realize_fit, repeated_oracle, static_counts,
)
from sana_skip_continuation_budget import ALIGNED, PANELS, WORD


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-sana-feedback-format-menu/service.json.gz"


class SkipCalendar(PackedCalendar):
    def __init__(self, counts, metadata, selector, skip_masks, placement):
        super().__init__(counts, metadata, 2, selector)
        self.skip_masks = skip_masks
        self.placement = placement
        self.skip_row = 0
        self.skip_end = 0
        self.skip_bus = 0
        self.skip_tags = {}

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super().add
        if kind != "skip":
            return add(resource, amount, kind, *dependencies, ticks=ticks)
        assert resource == "dma" and amount == WORD and self.skip_row < self.skip_end
        _, panel, _ = self.coordinate
        row = self.skip_row
        self.skip_row += 1
        code = self.skip_masks[row, panel]
        if not code or self.placement == "raw":
            self.skip_bus += WORD
            return add(resource, amount, kind, *dependencies, ticks=ticks)
        size = ALIGNED[code]
        if self.placement == "late":
            raw = add("dma", WORD, "skip_reencode_read", *dependencies)
            encoded = add("vector", 0, "skip_reencode", raw, ticks=2)
            stored = add("dma", size, "skip_reencode_write", encoded)
            self.skip_bus += WORD + size
            if row not in self.skip_tags:
                tag = add("dma", 32, "skip_tag_write", stored)
                self.skip_tags[row] = add("dma", 32, "skip_tag_read", tag)
                self.skip_bus += 64
            dependencies = stored, self.skip_tags[row]
        self.skip_bus += size
        # The existing logical inventory describes the BF16 delivery.
        # The DMA calendar now issues the actual packed byte count.
        loaded = add(resource, amount, kind, *dependencies, ticks=size // RATES[0])
        if self.placement == "late":
            return add("vector", 0, "skip_decode", loaded, ticks=1)
        return loaded


class SkipProjection(PackedProjection):
    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        self.cal.skip_row, self.cal.skip_end = first, last
        result = super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                               reuse_weights=reuse_weights)
        if stop_k == self.shape.k_blocks:
            assert self.cal.skip_row == last
        return result


def evaluate(cohort, resource, counts, metadata, selector, masks, placement):
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    tail = phased_tail(shape, cohort["receivers"], dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    totals = [sum(group_bytes(n, metadata) for panel in cut for n in panel) for cut in counts]
    original = raw.rows * shape.panels * SECTOR
    scratch = 2 * LINE if max(totals) != original or metadata != "static" else 0
    skip_scratch = 2 * LINE if placement == "late" else 0
    reserve = raw.result_bytes - original + max(totals) + scratch + skip_scratch
    traffic = 2 * sum(totals) * (shape.rows // raw.rows)
    fit = replace(raw, result_bytes=reserve, feedback_bytes=traffic), None, 0
    cal = SkipCalendar(counts, metadata, selector, masks, placement)
    series = realize_fit(shape, fit, "paid_512", True, QUOTA, True, True,
                         tail, cal, SkipProjection, recycle=True, capacity=cohort["capacity"])
    legal = [row for row in series["schedules"] if row["first_qkv_tile"] <= CUTOFF]
    assert legal
    best = min(legal, key=lambda row: row["qk_export"])
    payload = np.asarray(ALIGNED)[masks]
    just_skip = int(payload.sum())
    tags = np.count_nonzero(masks.any(axis=-1)) * 32
    changes = int(np.count_nonzero(masks))
    raw_peak = shape.rows * shape.panels * WORD
    if placement == "late":
        expected = just_skip + 2 * tags + int(payload[masks != 0].sum()) + changes * WORD
    elif placement == "optimistic":
        expected = just_skip
    else:
        expected = raw_peak
    assert cal.skip_bus == expected
    return dict(placement=placement, selector=selector, feedback_reservation=reserve, skip_scratch=skip_scratch,
                skip_bus=cal.skip_bus, original_skip_peak=raw_peak,
                settled_skip_bytes=int(raw_peak if placement == "raw" else just_skip + tags), retained=series["retained"],
                first=best["first_qkv_tile"], final=best["qk_export"], policy=best["policy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    formats = json.loads(args.formats.read_bytes())
    cohort, resource = [json.loads(p.read_bytes()) for p in (ARCHIVE, GEOMETRY)]
    parent = json.loads(gzip.decompress(PARENT.read_bytes()))
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    groups = raw.rows // GROUP
    height = resource["shape"]["rows"]
    fixed = next(r for r in formats["fixed"] if r["criterion"] == "shared"
                 and r["min_int8"] == 8 and r["fit"] == "all")
    assert not any(fixed["skip"]) and fixed["held_pass"] == 32
    plan = static_counts(fixed["feedback"], groups)
    empty = np.zeros((height, PANELS), dtype=np.int8)
    base = evaluate(cohort, resource, plan, "static", 0, empty, "raw")
    previous = next(case for case in parent["cases"] if case["label"] == "static_8_8"
                    and case["early"] and case["price"] == 2)
    assert (base["first"], base["final"], base["feedback_reservation"]) == (
        previous["best"]["first_qkv_tile"], previous["best"]["qk_export"], previous["feedback_reservation"])
    candidates = sorted((r for r in formats["oracle"] if r["criterion"] == "shared"),
                        key=lambda r: (r["row"], r["min_int8"]))
    selected = {r["row"]: r for r in candidates}
    assert sorted(selected) == list(range(64))
    # Every feedback recipe is legal with the original skip on this same
    # row. The raw control thus preserves the entire feedback choice.
    assert all(max(r["witness"]["max_feedback"]) <= formats["tolerance"] for r in selected.values())
    counts = repeated_oracle([r["feedback"] for r in selected.values()], groups)
    masks = np.resize(np.array([r["skip"] for r in selected.values()]), (height, PANELS))
    cases = [base]
    for selector in (0, 1):
        for placement in ("raw", "optimistic", "late"):
            cases.append(evaluate(cohort, resource, counts, "fused", selector, masks, placement))
    print(cases, flush=True)
    args.output.write_text(json.dumps(dict(parent=digest(PARENT), inputs=digest(args.formats), cases=cases),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
