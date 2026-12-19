"""Enumerate charged whole-layer GEMM/residual placement menus from archived shapes."""

import argparse
from dataclasses import asdict, dataclass
import gzip
import json
from hashlib import sha256
from math import prod
from pathlib import Path


BANK_WORD = 256
RHS_BLOCK = 128 * BANK_WORD
FP32_WORD = 2 * BANK_WORD
VECTOR_STAGING = 4 * BANK_WORD
ARGUMENT_CAPACITY = 2 * 1024**2
GLOBAL_CAPACITY = 64 * 1024**2
RESULT_CAPACITIES = (256 * 1024, 512 * 1024, 1024**2, 2 * 1024**2)
PLACEMENTS = ("resident_separate", "resident_alias", "stream_skip")


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class Shape:
    rows: int
    k: int
    n: int

    @property
    def k_blocks(self):
        return ceil_div(self.k, 128)

    @property
    def panels(self):
        return ceil_div(self.n, 128)

    @property
    def lhs(self):
        return self.rows * self.k_blocks * BANK_WORD

    @property
    def rhs(self):
        return self.panels * self.k_blocks * RHS_BLOCK

    @property
    def output(self):
        return self.rows * self.panels * BANK_WORD


def groups(total, width):
    return tuple((start, min(total, start + width)) for start in range(0, total, width))


def result_peak(shape, row_tile, n_tile, order, boundary, placement):
    """Retained address-range inventory, including full-K FP32 reduction state."""
    if order == "row_k":
        # Revisit every N panel on each K step. Full-width FP32 state stays
        # until the last K step, then the row cohort can go to the receiver.
        partial = row_tile * shape.panels * FP32_WORD
        plane = row_tile * shape.panels * BANK_WORD
        reserved = {"resident_separate": 2 * plane, "resident_alias": plane,
                    "stream_skip": 0}
        if placement == "resident_separate" and boundary == "global":
            reserved[placement] = plane + row_tile * n_tile * BANK_WORD
        return partial + reserved[placement] + VECTOR_STAGING
    # The critical rectangular tile is either the final row tile or the full
    # tile directly preceding it. The earliest full tile covers the final N
    # group, where prior retained rows are reset by the row consumer.
    tail = (shape.rows - 1) // row_tile * row_tile
    row_starts = {0, tail, max(0, tail - row_tile)}
    result = 0
    for first_panel, end_panel in groups(shape.panels, n_tile):
        panels = end_panel - first_panel
        for start in row_starts:
            current = min(row_tile, shape.rows - start)
            partial = current * panels * FP32_WORD
            if placement != "stream_skip":
                owner_rows = current if order == "row" else shape.rows
                fixed = owner_rows * shape.panels * BANK_WORD
                if placement == "resident_alias":
                    resident = fixed
                elif boundary == "local":
                    resident = 2 * fixed
                else:
                    resident = fixed + current * panels * BANK_WORD
            elif boundary == "global":
                resident = 0
            elif order == "row":
                resident = current * first_panel * BANK_WORD
            else:
                pending_rows = shape.rows - start if end_panel == shape.panels else shape.rows
                already_added = 0 if end_panel == shape.panels else start * panels
                resident = (pending_rows * first_panel + already_added) * BANK_WORD

            before_join = resident + partial
            end_join = resident
            if placement == "stream_skip" and boundary == "local":
                end_join += current * panels * BANK_WORD
            result = max(result, before_join, end_join)
    return result + VECTOR_STAGING


def audit_stream_peak(shape, plan):
    """Walk every rectangular visit to check the reduced peak formula."""
    before = len(groups(shape.rows, plan["row_tile"]))
    after = len(groups(shape.panels, plan["n_tile"]))
    outstanding = [0] * before
    live = 0
    max_live = 0
    row_tiles = groups(shape.rows, plan["row_tile"])
    panel_tiles = groups(shape.panels, plan["n_tile"])
    if plan["order"] == "row_k":
        # Explicitly retain all panel accumulators across ascending K steps.
        peak = 0
        for row_start, row_end in row_tiles:
            rows = row_end - row_start
            live_panels = set()
            for group in range(shape.k_blocks):
                for first, last in panel_tiles:
                    for panel in range(first, last):
                        live_panels.add(panel)
                        peak = max(peak, len(live_panels) * rows * FP32_WORD)
                        if group + 1 == shape.k_blocks:
                            live_panels.remove(panel)
            assert not live_panels
        assert peak + VECTOR_STAGING == plan["result_bytes"]
        return
    if plan["order"] == "row":
        visits = ((m, n) for m in range(before) for n in range(after))
    else:
        visits = ((m, n) for n in range(after) for m in range(before))
    for m, n in visits:
        r = row_tiles[m][1] - row_tiles[m][0]
        p = panel_tiles[n][1] - panel_tiles[n][0]
        scratch = r * p * FP32_WORD
        max_live = max(max_live, live + scratch)
        if plan["boundary"] == "local":
            retained = r * p * BANK_WORD
            live += retained
            outstanding[m] += retained
            max_live = max(max_live, live)
            if n + 1 == after:
                live -= outstanding[m]
                outstanding[m] = 0
    assert live == 0
    assert max_live + VECTOR_STAGING == plan["result_bytes"]


def evaluate(shape, rows, panels, order, pinned, boundary, placement, result_bytes):
    n_groups = ceil_div(shape.panels, panels)
    m_groups = ceil_div(shape.rows, rows)
    panel_weight = shape.k_blocks * RHS_BLOCK
    if order in ("row", "row_k"):
        # Load the complete LHS row tile once. Persistent whole-K RHS panels
        # are full-range records. The remaining RHS uses a one-K-block stage.
        rhs_stage = min(panels, shape.panels - pinned) * RHS_BLOCK
        lhs_steps = 1 if order == "row_k" else shape.k_blocks
        arguments = rows * lhs_steps * BANK_WORD + pinned * panel_weight + rhs_stage
        lhs = shape.lhs
        rhs = (pinned + (shape.panels - pinned) * m_groups) * panel_weight
    else:
        # Keep a whole-K RHS panel group and circulate a K block of LHS.
        arguments = panels * panel_weight + rows * BANK_WORD
        lhs = shape.lhs * n_groups
        rhs = shape.rhs
    # Match the boundary at a row consumer. The global plan writes and rereads
    # completed BF16 panel data. The local plan directly feeds the consumer.
    backing_output = 2 * shape.output if boundary == "global" else 0
    return dict(order=order, boundary=boundary, placement=placement,
                row_tile=rows, n_tile=panels, pinned_n_panels=pinned,
                row_tiles=m_groups, n_groups=n_groups, argument_bytes=arguments,
                result_bytes=result_bytes, lhs_bytes=lhs, rhs_bytes=rhs,
                skip_bytes=shape.output, backing_output_bytes=backing_output,
                global_traffic_bytes=lhs + rhs + shape.output + backing_output)


def search(shape):
    best = {}
    counts = {}
    for rows in range(1, shape.rows + 1):
        for panels in range(1, shape.panels + 1):
            for order in ("row", "row_k", "panel"):
                max_pinned = min(shape.panels, ARGUMENT_CAPACITY // (shape.k_blocks * RHS_BLOCK))
                for boundary in ("local", "global"):
                    for placement in PLACEMENTS:
                        result_bytes = result_peak(shape, rows, panels, order, boundary, placement)
                        if result_bytes > RESULT_CAPACITIES[-1]:
                            continue
                        for pinned in range(max_pinned + 1) if order != "panel" else (0,):
                            plan = evaluate(shape, rows, panels, order, pinned, boundary,
                                            placement, result_bytes)
                            if plan["argument_bytes"] > ARGUMENT_CAPACITY:
                                continue
                            for cap in RESULT_CAPACITIES:
                                if result_bytes > cap:
                                    continue
                                key = (cap, order, boundary, placement)
                                counts[key] = counts.get(key, 0) + 1
                                rank = (plan["global_traffic_bytes"], result_bytes,
                                        plan["argument_bytes"])
                                if key not in best or rank < best[key][0]:
                                    best[key] = rank, plan
    records = []
    for key, (_, plan) in sorted(best.items()):
        if plan["placement"] == "stream_skip":
            audit_stream_peak(shape, plan)
        records.append(dict(result_budget=key[0], feasible_plans=counts[key], **plan))
    return dict(shape=asdict(shape), compulsory_once_bytes=shape.lhs + shape.rhs + shape.output,
                padded_bf16_output_bytes=shape.output,
                matrix_panel_issues=shape.rows * shape.panels * shape.k_blocks,
                best=records)


def read_payload(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sana", required=True, type=Path)
    parser.add_argument("--convnext", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sana = read_payload(args.sana)
    shapes = set()
    for entry in sana["calls"]:
        batch, k, height, width = entry["input_shape"]
        out_batch, n, out_height, out_width = entry["output_shape"]
        if (batch, height, width) != (out_batch, out_height, out_width):
            raise ValueError("archive no longer describes a pointwise projection")
        shapes.add(Shape(batch * height * width, k, n))
    if len(shapes) != 1:
        raise ValueError("expected one producer geometry in the archive")
    convnext = read_payload(args.convnext)
    source = next(operand for operand in convnext["calls"]
                  if operand["layer"] == "stages.1.blocks.0.mlp.fc2")
    *src, k = source["source_shape"]
    *dst, n = source["full_output_shape"]
    if src != dst:
        raise ValueError("the geometry control no longer describes a pointwise projection")
    results = dict(sana=search(shapes.pop()), convnext_geometry=search(Shape(prod(src), k, n)))
    for record in results.values():
        backing_reservation = record["compulsory_once_bytes"] + record["padded_bf16_output_bytes"]
        if backing_reservation > GLOBAL_CAPACITY:
            raise ValueError("declared global store cannot hold one complete workload")
        record["backing_reservation_bytes"] = backing_reservation
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs={"sana": sha256(args.sana.read_bytes()).hexdigest(),
                "convnext": sha256(args.convnext.read_bytes()).hexdigest()},
        argument_budget=ARGUMENT_CAPACITY,
        global_budget=GLOBAL_CAPACITY, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
