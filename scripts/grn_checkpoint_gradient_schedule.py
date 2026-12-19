"""Price a dense weight-gradient reader of saved and regenerated ConvNeXt rows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from grn_checkpoint_recompute import GROUPS, LOCAL, PANEL, ROWS_PER_GROUP, archived, run, ticks, GRADIENT
from residual_k_service_calendar import Calendar, PRIORITIES


RESULT_RATE = 256
WEIGHT_BYTES = PANEL**2 * 2
CASE_PRICES = ((1, 256), (1, 4096), (1, 8192), (8, 256), (8, 4096))


def forward_ticks(raw, compact, exact):
    encoded = GROUPS - exact
    return GROUPS * ticks(raw, LOCAL) + encoded * (
        ticks(raw, LOCAL) + ticks(compact, LOCAL) + ticks(ROWS_PER_GROUP * PANEL * 6, PANEL)
    )


def fixed_input(cal, panel, exact, encoded, reusable):
    raw_bytes = exact * ROWS_PER_GROUP * PANEL * 2
    raw = cal.add("dma", raw_bytes, "saved_bf16", reusable)
    encoded_bytes = encoded * ROWS_PER_GROUP * PANEL
    scale_bytes = encoded * ROWS_PER_GROUP * 2 if panel % 2 == 0 else 0
    packed = cal.add("dma", encoded_bytes + scale_bytes, "saved_int8", reusable)
    decoded = cal.add("vector", 0, "decode_activation", packed, ticks=encoded * ROWS_PER_GROUP)
    return cal.join(raw, decoded)


def restore_input(cal, rows, k_tiles, issue, previous_core, inputs, stats, reusable):
    core = previous_core
    for _ in range(k_tiles):
        setup = cal.add("matrix", WEIGHT_BYTES, "fc1_program", core, inputs, reusable)
        core = cal.add("matrix", rows * PANEL * 2, "fc1_issue", setup, ticks=issue * rows)
    # Keep one FP32 FC1 partial across K slices and deliver the final panel
    # to the vector unit before reusing that same array context.
    pulled = cal.add("result", rows * PANEL * 4, "fc1_export", core)
    normalized = cal.add("vector", 0, "gelu_and_grn", pulled, stats, ticks=4 * rows)
    delivered = cal.add("dma", rows * PANEL * 2, "restored_activation", normalized, reusable)
    return pulled, delivered


def late_calendar(geometry, fixed, compact, raw, issue, rhs, slots, replay):
    cal = Calendar(LOCAL, RESULT_RATE, rhs)
    hidden_panels = ticks(geometry["hidden"], PANEL)
    k_tiles = ticks(geometry["input_width"], PANEL)
    exact = fixed["mask"].bit_count() if replay is None else GROUPS - replay["missing"]
    encoded = GROUPS - exact if replay is None else 0
    args_bytes = (slots + 1) * WEIGHT_BYTES
    if replay is None:
        forward = forward_ticks(raw, compact, exact)
        inputs = stats = None
    else:
        checkpoint = replay["checkpoint_bytes"] * replay["missing"]
        forward = GROUPS * ticks(raw, LOCAL) + ticks(checkpoint, LOCAL) + ticks(replay["summary_bytes"], LOCAL)
        inputs = cal.add("dma", checkpoint, "checkpoint_input")
        stats = cal.add("dma", replay["summary_bytes"], "saved_grn_norm")
        padded_checkpoint = replay["missing"] * ROWS_PER_GROUP * k_tiles * PANEL * (replay["input_bits"] // 8)
        args_bytes += k_tiles * hidden_panels * WEIGHT_BYTES + padded_checkpoint + replay["summary_bytes"]
    assert args_bytes <= 2 * 1024**2
    last_core = None
    reusable = [None] * slots
    for panel in range(hidden_panels):
        slot = panel % slots
        saved = fixed_input(cal, panel, exact, encoded, reusable[slot])
        restored = None
        if replay is not None:
            rows = replay["missing"] * ROWS_PER_GROUP
            last_core, restored = restore_input(cal, rows, k_tiles, issue, last_core, inputs, stats, reusable[slot])
        if panel == 0 or replay is not None:
            last_core = cal.add("matrix", WEIGHT_BYTES, "dy_program", last_core)
        final = cal.add("matrix", PANEL * PANEL * 2, "dw_issue", last_core, saved, restored, ticks=PANEL * issue)
        last_core = cal.add("result", PANEL * PANEL * 4, "dw_fp32_export", final)
        cal.add("vector", 0, "row_ready", last_core, ticks=0)
        reusable[slot] = final
    assert cal.bytes["dw_issue"] == geometry["hidden"] * PANEL * 2
    assert cal.bytes["dy_program"] == (WEIGHT_BYTES if replay is None else hidden_panels * WEIGHT_BYTES)
    if replay is not None:
        assert cal.bytes["fc1_program"] == k_tiles * hidden_panels * WEIGHT_BYTES
        assert cal.bytes["fc1_issue"] == replay["issues"] * PANEL * 2
    best = min((cal.simulate(p) for p in PRIORITIES), key=lambda row: (row["finish"], row["policy"]))
    return dict(total=forward + best["finish"], forward_ticks=forward, args_bytes=args_bytes,
                result_scratch_bytes=geometry["hidden"] * PANEL * 4 + (
                    0 if replay is None else replay["missing"] * ROWS_PER_GROUP * PANEL * 4
                ), activation_peak=fixed["peak"] if replay is None else replay["peak"], slots=slots,
                checkpoint_bits=None if replay is None else replay["input_bits"], **best)


def execute():
    bound = run()
    grad, _ = archived(GRADIENT)
    compact = grad["widths"]["8"]["compact_bytes"]
    raw = grad["widths"]["8"]["raw_bytes"]
    cases = []
    for issue, rhs in CASE_PRICES:
        layouts = [
            late_calendar(bound["geometry"], bound["fixed"], compact, raw, issue, rhs, slots, replay)
            for replay in (None, *(row for row in bound["rows"] if not row["materialized"]))
            for slots in (1, 2)
        ]
        cases.append(dict(issue=issue, rhs=rhs, choices=layouts))
    return dict(status="complete", bounds=bound, dense_cases=cases,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = execute()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for case in output["dense_cases"]:
        print(case["issue"], case["rhs"], [(c["checkpoint_bits"], c["slots"], c["total"]) for c in case["choices"]])


if __name__ == "__main__":
    main()
