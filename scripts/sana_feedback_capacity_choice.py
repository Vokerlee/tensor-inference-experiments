"""Compare the packed-format SANA route with static retiling and backing."""

import argparse
from dataclasses import asdict, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import CONTEXT_ROWS
from residual_k_span_feedback import cohort_plans, panel_control
from sana_cohort_qkv_release import ChainedCalendar, ChainedProjection
from sana_feedback_format_service import (
    ARCHIVE, CUTOFF, GEOMETRY, GROUP, LINE, QUOTA, RATES, SECTOR, PackedCalendar,
    PackedProjection, Shape, actor, group_bytes, phased_tail, realize_fit,
    repeated_oracle, static_counts,
)
from sana_feedback_resource_sensitivity import FEEDBACK, exact_spill_layout
from sana_ordered_consumer import REPORTS


ARCHIVED = REPORTS / "2026-12-20-sana-feedback-format-menu"
CAPS = (640 * 1024, 656 * 1024, 704 * 1024, 1536 * 1024)
M_CHOICES = (128, 256, 320, 384, 448, 480, 512)
PLACEMENTS = ("none", "first", "last", "wide")
ROOT_PRICE = 2


def tile_rows(total, tile, start):
    return min(total - start, tile)


def group_rows(rows, group):
    return max(0, min(rows - group * GROUP, GROUP))


def packed_size(rows, narrow, metadata):
    if rows == GROUP and metadata != "atlas":
        return group_bytes(narrow, metadata)
    payload = (2 * rows - narrow + 3) // 4 * LINE
    scale = LINE if narrow and metadata != "atlas" else 0
    return payload + scale


class TileProjection(PackedProjection):
    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        rows = self.plan["rows"]
        start = first // rows * rows
        self.cal.cohort_rows = tile_rows(self.shape.rows, rows, start)
        self.cal.coordinate = (start_k // self.plan["span"], panel, (first - start) // GROUP)
        return ChainedProjection.chunk(self, panel, first, last, start_k, stop_k, lhs, backing,
                                       rhs_load, reuse_weights=reuse_weights)


class StreamedFeedback(PackedCalendar):
    """Offer an optimistic direct path between the codec and existing DMA."""

    def __init__(self, counts, metadata, selector, spilled):
        super().__init__(counts, metadata, ROOT_PRICE, selector)
        self.spilled = spilled
        self.cohort_rows = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if kind not in FEEDBACK:
            return super().add(resource, amount, kind, *dependencies, ticks=ticks)
        phase, panel, group = self.coordinate
        writing = kind == "fp32_write"
        cut = phase if writing else phase - 1
        spilled = (panel, group) in self.spilled[cut]
        rows = group_rows(self.cohort_rows, group)
        assert amount == rows * LINE and rows
        if not spilled and rows == GROUP and self.metadata != "atlas":
            return super().add(resource, amount, kind, *dependencies, ticks=ticks)

        add = super(ChainedCalendar, self).add
        narrow = min(rows, self.counts[cut][panel][group])
        wide = rows - narrow
        atlas = self.metadata == "atlas" and narrow
        transfer_scale = atlas and (group * GROUP + rows == self.cohort_rows if writing else group == 0)
        if transfer_scale and not writing:
            scales = add("result", LINE, kind, *dependencies)
            dependencies = (scales,)
        if writing and self.selector:
            selected = add("vector", 0, "select_feedback_width", *dependencies, ticks=rows)
            dependencies = (selected,)
        if writing and narrow:
            encoded = add("vector", 0, "encode_feedback", *dependencies, ticks=ROOT_PRICE*narrow)
            dependencies = (encoded,)
        size = packed_size(rows, narrow, self.metadata)
        if spilled:
            if writing and wide:
                converted = add("result", 0, "backed_fp16_conversion", *dependencies, ticks=wide)
                dependencies = (converted,)
            transferred = add("dma", size, kind + "_global", *dependencies)
            if not writing and wide:
                converted = add("result", 0, "backed_fp16_conversion", transferred, ticks=wide)
            else:
                converted = None
        else:
            transferred = add("result", size, kind, *dependencies, ticks=size // SECTOR + wide)
            converted = None
        if transfer_scale and writing:
            return add("result", LINE, kind, transferred)
        if writing:
            return transferred
        unpacked = add("vector", 0, "decode_feedback", transferred, ticks=narrow) if narrow else None
        return self.join(transferred, unpacked, converted)


def atlas_bytes(cut, metadata):
    return sum(any(panel) for panel in cut) * LINE if metadata == "atlas" else 0


def layout(counts, metadata, raw, capacity, panels, placement):
    room = capacity - QUOTA * panels * SECTOR
    base = raw.result_bytes - raw.rows * panels * SECTOR
    # Encoder scratch is shared across the two cuts and all groups. The
    # atlas also keeps one read and one write scale line in the codec.
    scratch = 4 * LINE if metadata == "atlas" else 2 * LINE
    selected = []
    resident = []
    for cut in counts:
        sizes = {(i, j): packed_size(group_rows(raw.rows, j),
                                    min(n, group_rows(raw.rows, j)), metadata)
                 for i, panel in enumerate(cut) for j, n in enumerate(panel)}
        kept = sum(sizes.values()) + atlas_bytes(cut, metadata)
        if placement == "wide":
            order = sorted(sizes, key=lambda a: (-sizes[a], a))
        else:
            order = sorted(sizes, reverse=placement == "last")
        moved = set()
        for address in order:
            if base + kept + scratch <= room:
                break
            if placement == "none":
                return None
            kept -= sizes[address]
            moved.add(address)
        if base + kept + scratch > room:
            return None
        selected.append(moved)
        resident.append(kept)
    return base + max(resident) + scratch, selected


def endpoint(archived, budget, table, selector, metadata, packed_row, raw, tail, shape, placement, early):
    fitted = layout(table, metadata, raw, budget, shape.panels, placement)
    if fitted is None:
        return None
    reservation, spilled = fitted
    spill = 0
    local = 0
    for start in range(0, shape.rows, raw.rows):
        rows = tile_rows(shape.rows, raw.rows, start)
        for moved, cut in zip(spilled, table, strict=True):
            local += 2 * atlas_bytes(cut, metadata)
            for i, panel in enumerate(cut):
                for j, n in enumerate(panel):
                    width = group_rows(rows, j)
                    if not width:
                        break
                    amount = 2 * packed_size(width, min(n, width), metadata)
                    if (i, j) in moved:
                        spill += amount
                    else:
                        local += amount
    if placement != "none" and not spill:
        return None
    fit = replace(raw, result_bytes=reservation, feedback_bytes=local,
                  backing_bytes=raw.backing_bytes + spill), None, spill
    room = budget - QUOTA * shape.panels * SECTOR
    cal = StreamedFeedback(table, metadata, selector, spilled)
    record = realize_fit(shape, fit, packed_row, True, QUOTA, True, early, tail,
                         cal, TileProjection, capacity=budget,
                         recycle=early and reservation < room - shape.panels * SECTOR)
    out = annotate(record, family=packed_row, placement=placement)
    if budget == archived["capacity"] and early and raw.rows == 512 and placement == "none":
        previous = next(x for x in archived["cases"]
                        if x["label"] == packed_row and x["price"] == ROOT_PRICE and x["early"])
        assert previous["schedules"] == out["schedules"]
    return out


def annotate(record, family, placement):
    return dict(**record, family=family, placement=placement, feasible=min(
        (row for row in record["schedules"] if row["first_qkv_tile"] <= CUTOFF),
        key=lambda row: row["qk_export"], default=None,
    ))


def exact_case(budget, label, raw, shape, tail, early):
    room = budget - QUOTA * shape.panels * SECTOR
    fit = (raw, None, 0) if raw.result_bytes <= room else None
    if fit is None and raw.order == "cohort":
        fit = exact_spill_layout(shape, raw, room)
    if fit is None:
        return None
    output = realize_fit(shape, fit, label, False, QUOTA, True, early, tail,
                         ChainedCalendar(QUOTA, False), ChainedProjection, capacity=budget,
                         recycle=early and fit[0].result_bytes < room - shape.panels * SECTOR)
    if output is None:
        return None
    return annotate(output, family=label, placement="exact")


def plan_menu(shape, baseline):
    by_rows = {}
    exact = {}
    exact_limit = {}
    half = cohort_plans(shape, CONTEXT_ROWS, "rolling_lhs", stored_word=SECTOR, traffic_word=SECTOR)
    for plan in half:
        if plan.span == baseline.span and plan.pinned_panels == baseline.pinned_panels and (
            plan.rhs_stage == baseline.rhs_stage and plan.rows in M_CHOICES
        ):
            by_rows[plan.rows] = plan
        if plan.order == "complete" and plan.rows in M_CHOICES:
            key = plan.rows, plan.pinned_panels
            if key not in exact or plan.backing_bytes < exact[key].backing_bytes:
                exact[key] = plan
        if plan.order == "cohort" and plan.span in (8, 12) and plan.rows in M_CHOICES:
            key = plan.rows, plan.span
            if key not in exact_limit or plan.backing_bytes < exact_limit[key].backing_bytes:
                exact_limit[key] = plan
    qkv_controls = list(panel_control(shape, CONTEXT_ROWS, "rolling_lhs"))
    assert by_rows[512] == baseline
    # Convert the candidate K-window layouts back to exact feedback.
    spills = [replace(p, result_bytes=p.result_bytes + p.rows*shape.panels*SECTOR,
                      feedback_bytes=2*p.feedback_bytes) for p in exact_limit.values()]
    return by_rows, [*exact.values(), *qkv_controls, *spills]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    formats_blob = gzip.decompress((ARCHIVED / "formats.json.gz").read_bytes())
    formats = json.loads(formats_blob)
    prior = json.loads(gzip.decompress((ARCHIVED / "service.json.gz").read_bytes()))
    assert sha256(formats_blob).hexdigest() == prior["formats_sha256"]
    cohort, resource = [json.loads(p.read_bytes()) for p in (ARCHIVE, GEOMETRY)]
    shape = Shape(**resource["shape"])
    baseline = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    tail = phased_tail(shape, cohort["receivers"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    compiled, exact = plan_menu(shape, baseline)
    labels = {"complete": "whole_k", "panel_backing": "panel_backing", "cohort": "exact_window"}
    profiles = []
    for budget in CAPS:
        rows = []
        for raw in compiled.values():
            if budget == prior["capacity"] and raw.rows != 512:
                continue
            groups = (raw.rows + GROUP - 1) // GROUP
            static = static_counts(formats["controls"][-1]["best"]["pattern"], groups)
            candidates = [("static_8_8", 0, "static", static)]
            if budget != prior["capacity"]:
                candidates.append(("static_atlas", 0, "atlas", static))
            if raw.rows % GROUP == 0:
                oracle = repeated_oracle(formats["oracle"]["patterns"], groups)
                candidates.append(("row_oracle_compact", 1, "fused", oracle))
            for family, selector, metadata, table in candidates:
                for placement in PLACEMENTS if budget != prior["capacity"] else ("none",):
                    for early in (False, True):
                        record = endpoint(prior, budget, table, selector, metadata, family, raw,
                                          tail, shape, placement, early)
                        if record is not None:
                            rows.append(record)
        if budget != prior["capacity"]:
            for raw in exact:
                for early in (False, True):
                    if early and raw.order == "panel_backing":
                        continue
                    record = exact_case(budget, labels[raw.order], raw, shape, tail, early)
                    if record is not None:
                        rows.append(record)
        winners = {}
        for row in rows:
            outcome = row["feasible"]
            family = "row_oracle_compact" if row["family"] == "row_oracle_compact" else "static"
            if outcome is not None and (family not in winners or
                                        outcome["qk_export"] < winners[family]["feasible"]["qk_export"]):
                winners[family] = row
        profiles.append(dict(capacity=budget, winners=winners, cases=rows))
        print(budget, [(family, row["family"], row["plan"]["rows"], row["spill"],
                        row["feasible"]["first_qkv_tile"], row["feasible"]["qk_export"])
                       for family, row in winners.items()], len(rows), flush=True)
    output = dict(format_evidence_sha256=sha256(formats_blob).hexdigest(), deadline=CUTOFF,
                  plans=[asdict(raw) for raw in exact], profiles=profiles)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
