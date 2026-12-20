"""Price a finite wide-exception budget on the SANA feedback and QKV calendar."""

import argparse
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import Shape
from residual_layer_placement import BANK_WORD, FP32_WORD, ceil_div
from sana_cohort_qkv_release import (
    CAPACITY, PARENT, RATES, ChainedCalendar, ChainedProjection, actor, phased_tail, realize_fit, replay,
)
from sana_feedback_resource_sensitivity import FEEDBACK
from sana_ordered_consumer import REPORTS


ARCHIVE = REPORTS / "2026-12-20-sana-cohort-qkv-release" / "result.json"
FC2 = REPORTS / "2026-12-20-grn-fc2-feedback-precision" / "result.json.gz"
QUOTA = 2
DEADLINES = (650_000, 800_000, 900_000, None)
COUNTS = (0, 64, 256, 512, 1024)


class TaggedCalendar(ChainedCalendar):
    """Use a separate bank line for tags and price the range check on write."""

    def __init__(self, wide, place, detector_cycles, placement="spread", prefetch=False):
        super().__init__(QUOTA, narrow=True)
        self.wide = wide
        self.place = place
        self.detector_cycles = detector_cycles
        self.wide_words = 0
        self.placement = placement
        self.prefetch = prefetch
        self.prefetch_slot = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super(ChainedCalendar, self).add
        if kind not in FEEDBACK:
            return add(resource, amount, kind, *dependencies, ticks=ticks)
        assert not self.external_words and resource == "result"
        assert not amount % FP32_WORD and ticks is None
        vectors = amount // FP32_WORD
        wide = self.wide_words
        assert 0 <= wide <= vectors
        narrow = vectors - wide
        local_wide = wide if self.place == "local" else 0
        backing_wide = wide - local_wide

        if kind == "fp32_read" and self.prefetch and backing_wide:
            prior_save, core_ready = dependencies
            tagged = add("result", BANK_WORD, "feedback_tag_read", prior_save, self.prefetch_slot)
            remote = add("dma", backing_wide * FP32_WORD, kind + "_global", tagged)
            local = add("result", narrow * BANK_WORD, kind, tagged, core_ready, ticks=2 * narrow)
            self.prefetch_slot = self.join(local, remote)
            return self.prefetch_slot

        if kind == "fp32_read":
            tagged = add("result", BANK_WORD, "feedback_tag_read", *dependencies)
            prerequisites = (tagged,)
        else:
            checked = add("result", 0, "fp16_range_check", *dependencies,
                          ticks=vectors * self.detector_cycles)
            prerequisites = (checked,)
        local = add("result", (narrow + 2 * local_wide) * BANK_WORD, kind, *prerequisites,
                    ticks=2 * (narrow + local_wide))
        remote = add("dma", backing_wide * FP32_WORD, kind + "_global", *prerequisites)
        if kind == "fp32_write":
            return add("result", BANK_WORD, "feedback_tag_write", local, remote)
        return self.join(local, remote)


class TaggedProjection(ChainedProjection):
    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        tile = self.plan["rows"]
        base = first // tile * tile
        rows = min(tile, self.shape.rows - base)
        width = rows * self.shape.panels
        lower = panel * rows + (first - base)
        upper = lower + last - first
        if self.cal.placement == "clustered":
            self.cal.wide_words = max(0, min(upper, self.cal.wide) - lower)
        else:
            self.cal.wide_words = upper * self.cal.wide // width - lower * self.cal.wide // width
        return super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                             reuse_weights=reuse_weights)


def tagged_plan(shape, raw, count, place, *, placement="spread", prefetch=False):
    assert shape.rows % raw.rows == 0
    boundaries = ceil_div(shape.k_blocks, raw.span) - 1
    visits = 2 * boundaries * (shape.rows // raw.rows)
    words = raw.rows * shape.panels
    tag_reservation = ceil_div(ceil_div(words, 8), BANK_WORD) * BANK_WORD
    local = count if place == "local" else 0
    external = count if place == "global" else 0
    transfer_scratch = FP32_WORD if external else 0
    if prefetch:
        maximum = min(128, count) if placement == "clustered" else ceil_div(128 * count, words)
        transfer_scratch = BANK_WORD + maximum * FP32_WORD
    result = raw.result_bytes + tag_reservation + local * BANK_WORD + transfer_scratch
    local_feedback = raw.feedback_bytes + (local - external) * BANK_WORD * visits
    spill = external * FP32_WORD * visits
    p = replace(raw, result_bytes=result, feedback_bytes=local_feedback, backing_bytes=raw.backing_bytes + spill)
    return p, None, spill


def stats(catalogue):
    rows = [r for group in catalogue["results"] for r in group["rows"] if r["cuts"] == [128, 256]]
    results = {}
    for d in (128, 256):
        cohort = [r for r in rows if r["divisor"] == d]
        protected = [r for r in cohort if r["modes"]["fp16"]["bf16_error"] > 1/d]
        assert all(r["modes"]["fp32"]["bf16_error"] == 0 for r in protected)
        results[str(d)] = dict(rows=len(cohort), oracle_protected_rows=len(protected),
                               oracle_wide_writes=2 * len(protected),
                               fp16_overflow_writes=sum(f["mode"] == "fp32" for r in cohort
                                                        for f in r["modes"]["fp16"]["feedback"]))
    return results



def select_deadlines(archive, cases):
    by_case = [dict(**s, wide=c["wide"], place=c["place"], detector=c["detector"],
                    retained=c["retained"], result_bytes=c["result_bytes"],
                    early_group=c["early_group"], placement=c["placement"],
                    prefetch=c["prefetch"]) for c in cases for s in c["schedules"]]
    result = []
    for cutoff in DEADLINES:
        candidates = [s for c in archive["cases"] if not c["narrow"] for s in c["schedules"]
                      if cutoff is None or s["first_qkv_tile"] <= cutoff]
        exact = min(candidates, key=lambda x: x["qk_export"])
        exact_ticks = exact["qk_export"]
        frontier = []
        for place in ("local", "global"):
            for detector in (0, 1):
                subset = [r for r in by_case if r["place"] == place and r["detector"] == detector
                          and (cutoff is None or r["first_qkv_tile"] <= cutoff)]
                winner = min(subset, key=lambda r: r["qk_export"], default=None)
                beats = sorted({r["wide"] for r in subset if r["qk_export"] < exact_ticks})
                frontier.append(dict(place=place, detector=detector, best=winner, beats=beats))
        result.append(dict(deadline=cutoff, exact=exact, modes=frontier))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    archived = json.loads(prior)
    native = archived["receivers"]
    receiver = json.loads(PARENT.read_bytes())
    assert archived["receiver_sha256"] == sha256(PARENT.read_bytes()).hexdigest()
    resource = json.loads((REPORTS / "2026-12-20-sana-feedback-resource-sensitivity/result.json").read_bytes())
    shape = Shape(**resource["shape"])
    assert archived["capacity"] == CAPACITY and archived["rates"] == list(RATES)
    raw = actor(next(c["plan"] for c in archived["cases"] if c["label"] == "paid_512"))
    assert raw.rows == 512 and raw.span == 8
    tail = phased_tail(shape, native, dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    max_count = (CAPACITY - QUOTA * shape.panels * BANK_WORD - tagged_plan(shape, raw, 0, "local")[0].result_bytes) // BANK_WORD
    assert max_count >= max(COUNTS)
    # Check the earlier all-narrow layout without a tag or detector unchanged.
    for early in (False, True):
        base = replay(shape, raw, "paid_512", True, QUOTA, True, early, tail, recycle=early)
        assert base in archived["cases"]

    output = []
    for place, counts in (("local", (*COUNTS, max_count)), ("global", (*COUNTS, max_count))):
        for count in counts:
            fit = tagged_plan(shape, raw, count, place)
            for detector in (0, 1):
                for early in (False, True):
                    case = realize_fit(shape, fit, "paid_512", True, QUOTA, True, early, tail,
                                       TaggedCalendar(count, place, detector), TaggedProjection,
                                       recycle=early and fit[0].result_bytes + QUOTA * shape.panels * BANK_WORD
                                       < CAPACITY - shape.panels * BANK_WORD)
                    if case is None:
                        continue
                    assert case["traffic"]["feedback_tag_read"] == case["traffic"]["feedback_tag_write"] > 0
                    output.append(dict(**case, place=place, wide=count, detector=detector,
                                       placement="spread", prefetch=False))
            print(place, count, len(output), flush=True)

    for count in (1, 9, 64, 256, 512):
        for placement, prefetch in (("clustered", False), ("clustered", True), ("spread", True)):
            fit = tagged_plan(shape, raw, count, "global", placement=placement, prefetch=prefetch)
            for early in (False, True):
                cal = TaggedCalendar(count, "global", 1, placement, prefetch)
                case = realize_fit(shape, fit, "paid_512", True, QUOTA, True, early, tail,
                                   cal, TaggedProjection, recycle=early)
                assert case is not None
                assert case["traffic"]["feedback_tag_read"] == case["traffic"]["feedback_tag_write"] > 0
                output.append(dict(**case, place="global", wide=count, detector=1,
                                   placement=placement, prefetch=prefetch))
        print("extra_global", count, len(output), flush=True)

    fc2_bytes = FC2.read_bytes()
    data = dict(status="complete", archive_sha256=sha256(prior).hexdigest(),
                fc2_sha256=sha256(fc2_bytes).hexdigest(), fc2_reference=stats(json.loads(gzip.decompress(fc2_bytes))),
                local_capacity_limit=max_count, first_tile_deadlines=select_deadlines(archived, output), cases=output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + chr(10))


if __name__ == "__main__":
    main()
