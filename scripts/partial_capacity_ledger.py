"""Conditional ARG/RESULT capacity scenarios from captured full matmul shapes.

No clocks, bank mapping, DRAM traffic or globally optimal schedule is inferred.
M alignment and a 544-byte pending LOW record are explicit scenario parameters.
The named M-outer schedule promotes each prepared W bank once per M tile.
"""

import argparse
import json
import math
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def scenario(
    m,
    n,
    k,
    *,
    state_bytes,
    header_bytes,
    queue_rows,
    row_alignment,
    header_memory="arg",
    weight_bound_bytes=0,
    arg_budget=2 * 1024**2,
    result_budget=2 * 1024**2
):
    values = (m, n, k, state_bytes, row_alignment, arg_budget, result_budget)
    if any(type(v) is not int or v < 1 for v in values) or n % 128 or k % 256:
        raise ValueError("positive dimensions/budgets with N128/K256 groups required")
    if (
        state_bytes not in (2, 4)
        or header_bytes not in (0, 2, 4)
        or header_memory not in ("arg", "result")
        or weight_bound_bytes not in (0, 8)
        or type(queue_rows) is not int
        or queue_rows < 0
    ):
        raise ValueError("declared state/header widths and nonnegative queue required")
    panels = n // 128
    # One current K256 source cohort: BF16 raw, packed12-bit carrier, I8 LOW,
    # 16B scale/center/mode/degree/four-index-coefficient source packet per row.
    source_row = 256 * 2 + 256 * 12 // 8 + 256 + 16
    # Each W bank: I8 codes, F32 scales, I16 SUMW, declared64B descriptor/tags.
    weight_context = 256 * 128 + 128 * 4 + 128 * 2 + 64 + weight_bound_bytes
    fixed_arg = panels * weight_context + 64
    row_arg = source_row + (panels * header_bytes if header_memory == "arg" else 0)
    row_result = n * state_bytes + (
        panels * header_bytes if header_memory == "result" else 0
    )
    queued_result = queue_rows * 544
    max_arg = max(0, (arg_budget - fixed_arg) // row_arg)
    max_result = max(0, (result_budget - queued_result) // row_result)
    rows = min(m, max_arg, max_result) // row_alignment * row_alignment
    tiles = math.ceil(m / rows) if rows else None
    return dict(
        m=m,
        n=n,
        k=k,
        state_bytes=state_bytes,
        header_bytes_per_n128_row=header_bytes,
        header_memory=header_memory,
        requires_result_to_arg_header_path=bool(
            header_bytes and header_memory == "arg"
        ),
        weight_bound_metadata_bytes_per_context=weight_bound_bytes,
        queue_rows=queue_rows,
        queue_record_bytes=544,
        row_alignment=row_alignment,
        arg_budget_bytes=arg_budget,
        result_budget_bytes=result_budget,
        maximum_m_rows=rows,
        m_tiles=tiles,
        arg_reservation_bytes=fixed_arg + rows * row_arg,
        result_reservation_bytes=queued_result + rows * row_result,
        native_fp32_output_bytes=m * n * 4,
        named_schedule_weight_context_promotion_bytes=(
            tiles * (k // 256) * panels * weight_context if tiles else None
        ),
        prepared_full_weight_bytes=n * k + (k // 256) * n * 6,
        general_onchip_budget_bytes=64 * 1024**2,
        modeled_source_cohort_row_bytes=source_row,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-header-placement", action="store_true")
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and parent["full_predeclared_coverage"]
    shapes = sorted(
        {
            (
                math.prod(c["input_shape"][:-1]),
                c["output_shape"][-1],
                c["input_shape"][-1],
            )
            for c in parent["calls"]
        }
    )
    records = []
    for m, n, k in shapes:
        formats = (
            ((4, 0), (2, 0), (2, 2), (2, 4))
            if args.compare_header_placement
            else ((4, 0), (2, 0), (2, 2))
        )
        for state_bytes, header_bytes in formats:
            placements = (
                ("arg", "result")
                if args.compare_header_placement and header_bytes
                else ("arg",)
            )
            for placement in placements:
                for queue in (0, 128):
                    for alignment in (1, 64):
                        records.append(
                            scenario(
                                m,
                                n,
                                k,
                                state_bytes=state_bytes,
                                header_bytes=header_bytes,
                                queue_rows=queue,
                                row_alignment=alignment,
                                header_memory=placement,
                                weight_bound_bytes=(
                                    8
                                    if args.compare_header_placement and header_bytes
                                    else 0
                                ),
                            )
                        )
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        matrix_shapes=shapes,
        scenarios=records,
        limitations=[
            "Full dimensions come from captured model metadata; quality/source traces remain four sampled rows.",
            "Capacity-only proposed reservations, not implemented addresses, physical banks, ports, vector service, clocks or energy.",
            "Zero queue requires a separately verified streaming/join design; alignment1/64 are alternatives, not assertions about native ISA constraints.",
            "Header placement is explicit. ARG placement requires a proposed result-to-ARG path or separately priced GENERAL staging; no existing direct path or free bank port is assumed. RESULT placement consumes the same result arena as payload and queues.",
            "The placement comparison charges eight additional weight-bound bytes per context to scaled early-header variants, beyond the existing64-byte descriptors. Observer-free FP16/FP32 controls do not need that bound metadata.",
            "All N128 weight banks for ONE K group are reserved; no full weight matrix residency in ARG is assumed.",
            "Weight promotions belong only to the named M-outer/K-inner/N-inner schedule and are not DRAM loads or a global minimum. N-outer schedules/source rematerialization or other caches are separate strong alternatives.",
            "Raw BF16 source is retained; no removal of vector/skip consumers or automatic global source compression is credited.",
        ]
    )
    save_report(output / "report.json", result)
    print(
        json.dumps(
            dict(status="complete", matrix_shapes=shapes, scenarios=len(records))
        )
    )


if __name__ == "__main__":
    main()
