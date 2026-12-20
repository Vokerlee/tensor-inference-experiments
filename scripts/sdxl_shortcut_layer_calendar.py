"""Audit a paid interior SDXL tile calendar against the shortcut service frontier."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import Calendar, PRIORITIES
from sdxl_shortcut_retention_frontier import MIB, PANEL, ROOT, TILE, WEIGHT_BLOCK, ceil_div


RESULT = ROOT / "reports/statistics/2026-12-20-sdxl-shortcut-frontier/result.json"
SIDE = 32
HALO = SIDE + 2
CHUNK = 128
ARGUMENT_CAPACITY = 2 * MIB
RESULT_CAPACITY = 2 * MIB
# Read 32 aligned BF16 elements plus two adjacent 32-byte transactions.
HALO_BACKING_COLUMNS = 64
PACKED_WORD = 256
PARTIAL_WORD = 512


def steps(size, chunk=CHUNK):
    return [min(chunk, size - start) for start in range(0, size, chunk)]


def configure(dma, reader, calendar_type=Calendar):
    cal = calendar_type(dma, 256, 256)
    cal.rates["argument"] = 256
    cal.rates["reader"] = reader if reader else 256
    return cal


def layout(cal, channels, halo, dependency, name):
    """Charge aligned NCHW reads, transpose into a caller-owned tile and normalize."""
    row_count = HALO if halo else SIDE
    useful = row_count * row_count * channels * 2
    from_backing = row_count * (HALO_BACKING_COLUMNS if halo else SIDE) * channels * 2
    load = cal.add("dma", from_backing, name + "_source", dependency)
    rearrange = cal.add("vector", useful, name + "_nchw_pack", load)
    stage = cal.add("argument", useful, name + "_stage", rearrange)
    return stage


class Projection:
    """Square interior tile, fixed K reduction, bounded matrix and return scratch."""

    def __init__(self, cal, reader, *, gather=None, mode_switch_ticks=0):
        self.cal = cal
        self.reader = reader
        self.gather = gather
        self.mode = "bf16"
        self.mode_switch_ticks = mode_switch_ticks
        self.core = None
        self.weight_slot = None
        self.lhs_slot = [None, None]
        self.lhs_epoch = 0
        self.retired = None

    def contract(self, k, n, rows, available, *, shortcut=False, block_ready=None,
                 resume=None, open_result=False, prepare_after=None, compact_output=False, lhs_extra=None,
                 return_sink=None, lhs_transform=None, input_start=0, completed_parts=None,
                 tile_formats=None, before_return=None):
        if not rows:
            return available
        formats = ("bf16",) * (k // PANEL) if tile_formats is None else tile_formats
        if tile_formats is not None:
            assert k % PANEL == 0 and k > 0
            assert all(mode in ("bf16", "fp8") for mode in formats)
            assert k // PANEL <= sum(1 if mode == "bf16" else 2 for mode in formats)
        assert block_ready is None or len(block_ready) == len(formats)
        assert n == PANEL or (resume is None and not open_result)
        op = "shortcut" if shortcut else "main"
        rhs_stage = self.weight_slot
        completion = self.cal.join(available, self.retired)
        batches = steps(rows)
        preparation = available if prepare_after is None else prepare_after
        lhs_path = "reader" if shortcut and self.reader else "argument"
        for _ in range(n // PANEL):
            compacted = None
            parts = [completion] * len(batches)
            if resume is not None:
                sources = resume if isinstance(resume, tuple) else (resume,) * len(batches)
                parts = [self.cal.add("result", batch * PARTIAL_WORD, op + "_partial_read", completion, source)
                         for batch, source in zip(batches, sources, strict=True)]
            for block, mode in enumerate(formats):
                if self.mode != mode:
                    self.core = self.cal.add("matrix", 0, "format_switch", self.core, available,
                                             ticks=self.mode_switch_ticks)
                    self.mode = mode
                weights = self.cal.add("dma", WEIGHT_BLOCK, op + "_rhs_fetch", rhs_stage, preparation)
                staged = self.cal.add("argument", WEIGHT_BLOCK, op + "_rhs_stage", weights)
                configured = self.cal.add("matrix", WEIGHT_BLOCK, op + "_program", staged, self.core, available)
                self.core = rhs_stage = configured
                for index, batch in enumerate(batches):
                    slot = self.lhs_epoch % len(self.lhs_slot)
                    self.lhs_epoch += 1
                    ready = None if block_ready is None else block_ready[block]
                    load_ticks = None if lhs_extra is None else batch + lhs_extra(block, index, batch)
                    if self.gather is not None:
                        assert lhs_extra is None
                        load_ticks = batch + self.gather(shortcut, block, index, batch, input_start)
                    lhs = self.cal.add(lhs_path, batch * PACKED_WORD, op + "_lhs",
                                       preparation, ready, self.lhs_slot[slot], ticks=load_ticks)
                    if lhs_transform is not None:
                        lhs = lhs_transform(block, index, batch, lhs)
                    self.core = self.cal.add("matrix", batch * PACKED_WORD, op + "_issue",
                                             self.core, lhs, parts[index], ticks=batch)
                    self.lhs_slot[slot] = self.core
                    destination = before_return(index, self.core) if before_return and block + 1 == len(formats) else None
                    result = self.cal.add("result", batch * PARTIAL_WORD, op + "_return", self.core, destination)
                    if block + 1 < len(formats):
                        # Keep at most one FP32 output panel over the tile.
                        parts[index] = self.cal.add("result", batch * PARTIAL_WORD,
                                                    op + "_partial_read", result)
                    elif open_result:
                        parts[index] = result if return_sink is None else return_sink(index, batch, result)
                        if parts[index] != result:
                            self.core = self.cal.join(self.core, parts[index])
                    else:
                        cast = self.cal.add("vector", batch * PACKED_WORD, op + "_bf16", result)
                        parts[index] = self.cal.add("result", batch * PACKED_WORD, op + "_output_local",
                                                    cast, compacted)
                        if compact_output:
                            compacted = parts[index]
            if completed_parts is not None:
                completed_parts.append(tuple(parts))
            completion = self.cal.join(*parts)
        self.weight_slot = rhs_stage
        self.retired = completion
        return completion


def replay(cut, dma, reader, cap, placement, order, late_first, *, calendar_type=Calendar,
           defer_projected_read=False, policies=PRIORITIES, gather=None, gather_bytes=0):
    k, n = cut["k"], cut["n"]
    early, pre_kept, raw_kept = (placement[x] for x in ("early", "projected_resident", "raw_resident"))
    late = TILE - early
    raw, projected = 2 * k, 2 * n
    assert 0 <= pre_kept <= early <= TILE and 0 <= raw_kept <= late
    reserved = pre_kept * projected + raw_kept * raw
    assert reserved <= cap
    cal = configure(dma, reader, calendar_type)
    proj = Projection(cal, reader, gather=gather)

    # This predecessor stands for the global first normalization statistics.
    # Both sides consume the same already-computed statistics and the same
    # raw BF16 input. Early precomputation is placed after the producer read.
    base = layout(cal, k, True, None, "norm1")
    norm1_bytes = HALO * HALO * raw
    # In-place normalization uses a row slab, after its raw shortcut
    # readers have either completed or obtained their explicitly priced copy.
    norm_scratch = SIDE * k * 2
    argument_peak = norm1_bytes + norm_scratch + 2 * CHUNK * PACKED_WORD + 2 * WEIGHT_BLOCK + gather_bytes
    assert argument_peak <= ARGUMENT_CAPACITY
    result_peak = 2 * TILE * projected + TILE * PARTIAL_WORD + 2 * CHUNK * PARTIAL_WORD
    duplicate = early * raw if order == "main_first" else 0
    peak_with_duplicate = TILE * projected + TILE * PARTIAL_WORD + duplicate + CHUNK * PARTIAL_WORD
    if max(result_peak, peak_with_duplicate) > RESULT_CAPACITY:
        return None

    raw_store = cal.add("result", raw_kept * raw, "retained_raw", base)
    release_raw = raw_store
    early_done = base
    if early and order == "early_first":
        early_done = proj.contract(k, n, early, base, shortcut=True)
        release_raw = cal.join(early_done, raw_store)
    if early and order == "main_first":
        copied = cal.add("argument", early * raw, "early_duplicate_read", base)
        copied = cal.add("result", early * raw, "early_duplicate_write", copied)
        release_raw = cal.join(copied, raw_store)

    normalized = cal.add("vector", norm1_bytes, "norm1_silu", release_raw,
                         ticks=ceil_div(norm1_bytes // 2, 128) * 3)
    main1 = proj.contract(9 * k, n, TILE, normalized)
    updated_stats = cal.add("vector", TILE * projected, "norm2_statistics", main1)
    if early and order == "main_first":
        # Complete the main checkpoint before reusing its local result
        # arena. The duplicated shortcut moves back to the argument store.
        main_pre_spill = cal.add("dma", TILE * projected, "main1_backing", main1)
        gather = cal.add("result", early * raw, "early_duplicate_reopen", main_pre_spill, updated_stats, copied)
        restage = cal.add("argument", early * raw, "early_duplicate_stage", gather)
        early_done = proj.contract(k, n, early, restage, shortcut=True)
    else:
        main_pre_spill = cal.add("dma", TILE * projected, "main1_backing", main1)

    early_local = cal.add("result", pre_kept * projected, "retained_projected", early_done)
    early_spill = cal.add("dma", (early - pre_kept) * projected, "projected_spill", early_done)
    # At full-layer scope the remaining cohorts contribute to this fence. The
    # selected cohort may not release either persistent representation yet.
    fence = cal.add("vector", 0, "spatial_fence", main_pre_spill, updated_stats,
                    early_local, early_spill, raw_store, ticks=0)

    conv2_input = layout(cal, n, True, fence, "norm2")
    normalized2 = cal.add("vector", HALO * HALO * projected, "norm2_silu", conv2_input,
                          ticks=ceil_div(HALO * HALO * n, 128) * 3)
    cached_raw = cal.add("result", raw_kept * raw, "retained_raw_read", fence)
    late_backing = cal.add("dma", (late - raw_kept) * raw, "late_raw_backing", fence)
    late_pack = cal.add("vector", (late - raw_kept) * raw, "late_raw_pack", late_backing)
    late_source = cal.add("argument", late * raw, "late_raw_stage", cached_raw, late_pack)
    if late_first:
        # Keep the main-path order and put late projection before its
        # conv2 matrix wave, once both feeds may start staging.
        shortcut_end = proj.contract(k, n, late, late_source, shortcut=True, input_start=early)
        main2 = proj.contract(9 * n, n, TILE, normalized2)
    else:
        main2 = proj.contract(9 * n, n, TILE, normalized2)
        shortcut_end = proj.contract(k, n, late, late_source, shortcut=True, input_start=early)

    shortcut_local = cal.add("result", pre_kept * projected, "retained_projected_read", fence,
                             main2 if defer_projected_read else None)
    early_reload = cal.add("dma", (early - pre_kept) * projected, "projected_reload", fence)
    main_join = cal.add("result", TILE * projected, "main2_add_operand", main2)
    late_join = cal.add("result", late * projected, "shortcut_add_operand", shortcut_end)
    mod = cal.add("vector", TILE * projected, "residual_add_scale", main_join, late_join,
                  shortcut_local, early_reload, ticks=TILE * (n // PANEL) * 2)
    stored = cal.add("dma", TILE * projected, "output_store", mod)
    cal.add("vector", 0, "row_ready", stored, ticks=0)

    winners = [cal.simulate(p) for p in policies]
    best = min(winners, key=lambda x: (x["finish"], x["policy"]), default={})
    # The selected static DAG can always finish by that calendar. A separate
    # pure matrix floor ignores setup repetitions and all layout restrictions.
    matrix_issues = TILE * (9 * k * n + 9 * n * n + k * n) // PANEL**2
    issue_bytes = (sum(cal.bytes[key] for key in ("shortcut_issue", "main_issue")))
    assert issue_bytes == matrix_issues * PACKED_WORD
    right_window = 2 * WEIGHT_BLOCK + 2 * CHUNK * PACKED_WORD
    late_argument_peak = HALO * HALO * projected + late * raw + right_window + gather_bytes
    assert late_argument_peak <= ARGUMENT_CAPACITY
    return dict(order=order, late_runs_first=late_first, cap=cap, reserved=reserved,
                static_counts=[early, pre_kept, raw_kept],
                matrix_issues=matrix_issues, argument_peak=max(argument_peak, late_argument_peak),
                result_peak=max(result_peak, peak_with_duplicate), bytes=dict(cal.bytes), **best)


def placements(profile, n):
    items = {
        label: profile[label] for label in ("late", "early", "static_split")
    }
    projected_rows = min(TILE, profile["retained_bytes"] // (2 * n))
    items["retain_only"] = dict(early=projected_rows, projected_resident=projected_rows, raw_resident=0)
    return items


def run():
    data = RESULT.read_bytes()
    cut, = (c for c in json.loads(data)["cuts"] if c["k"] == 512)
    records = []
    for case in cut["cases"]:
        dma = case["ports"]["dma"]
        reader = case["ports"]["dedicated"]
        cap = case["retained_bytes"]
        if not cap or case["slack"]:
            continue
        plans = {}
        # The same menus are evaluated even when they came from the other
        # port case. No model-specific numerical or future labels are used.
        cohort = [r for r in cut["cases"] if r["ports"]["dma"] == dma
                  and r["retained_bytes"] == cap and not r["slack"]]
        for c in cohort:
            for label, allocation in placements(c, cut["n"]).items():
                key = tuple(allocation[x] for x in ("early", "projected_resident", "raw_resident"))
                if key not in plans:
                    plans[key] = label, allocation
        candidates = [
            dict(label=label, **result)
            for label, allocation in plans.values()
            for order in ("early_first", "main_first")
            for late_first in (True, False)
            if (result := replay(cut, dma, reader, cap, allocation, order, late_first)) is not None
        ]
        best = min(candidates, key=lambda r: (r["finish"], r["reserved"]))
        records.append(dict(dma=dma, reader=reader, retained_bytes=cap, best=best, candidates=candidates))
    return dict(status="complete", archive_sha256=sha256(data).hexdigest(),
                tile=[SIDE, SIDE], tiled_rows=TILE, whole_rows=cut["rows"], cut=cut["name"],
                target_bytes=64 * MIB, cases=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for record in result["cases"]:
        print(record["dma"], record["reader"], record["retained_bytes"],
              record["best"]["finish"], record["best"]["static_counts"])


if __name__ == "__main__":
    main()
