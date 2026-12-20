"""Transfer the whole-line ownership rule to a forward and gradient reader."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from gradient_streamed_landing import (
    ALIGNMENT, ARENA, PANEL, RAW_BYTES, ROOT, ROWS, SLAB_ROWS, align,
    exact_source, independent_source, make_calendar, prepare,
)


SOURCE = ROOT / "reports/statistics/2026-12-20-gradient-streamed-landing/result.json"
CONTRACT = (
    "fc2_issue", "fc2_result", "gradient_operand_stage", "gradient_issue", "gradient_return",
)
LINE_WIDTHS = (32, 256, 512)
SLAB_SIZES = (SLAB_ROWS, 24, ROWS)


def line_inventory(prepared, width):
    _, slabs, lengths, writes, allocated = prepared
    read_total = 0
    write_total = 0
    payload = 0
    live_assembly = 0
    for key, items in slabs.items():
        offset = 0
        written = 0
        for index, packet in enumerate(items):
            identity = packet.panels[0], packet.start
            end = offset + 2 + lengths[identity]
            live_assembly = max(live_assembly, end - offset // width * width)
            read_total += align(end, width) - align(offset, width)
            write_end = end // width * width if index + 1 < len(items) else allocated[key]
            assert writes[identity] == write_end - written
            assert writes[identity] >= 0 and written % width == write_end % width == 0
            written = write_end
            offset = end
        assert written == align(offset, width) == allocated[key]
        payload += offset
        write_total += written
    assert read_total == write_total
    return dict(payload=payload, writes=write_total, reads=read_total,
                padding=write_total - payload, live_assembly=live_assembly)


def schedule(source, prepared, width, rows, traversal, slots, control, reference, *,
             stream=False, carry_byte=False):
    candidate = make_calendar(
        source, prepared, traversal, 4, True, slots, "slab", line_bytes=width,
        ordered_lines=True, control_ticks=control, directory=not stream, carry_byte=carry_byte,
    )
    inventory = line_inventory(prepared, width)
    assert candidate["bytes"]["slab_append"] == inventory["writes"]
    assert candidate["bytes"]["slab_read"] == inventory["reads"]
    assert all(candidate["bytes"][kind] == reference["bytes"][kind] for kind in CONTRACT)

    # A reservation at fixed addresses. The chronological writer can reuse
    # one tail after flushing each slab. An interleaved layout is granted
    # its complete settled address range in advance plus one tail per
    # panel. Two full transactions conservatively cover a boundary append
    # and its output or the late line already carried into the next read.
    active_tails = 1 if traversal == "K-major" else len(source[0]) // PANEL
    directory_scratch = candidate["descriptor"]
    append_scratch = max(2 * width, align(RAW_BYTES + 2, width))
    physical = candidate["settled"] + max(
        slots * RAW_BYTES + active_tails * width + append_scratch + directory_scratch,
        2 * RAW_BYTES + 2 * width,
    )
    peak = max(physical, candidate["peak"])
    reused_peak = None
    if stream:
        # The tail already in the first assembly line and the next encoded
        # record occupy that line and one other line before each flush.
        # A 512 B raw escape plus its header can exceed this reservation.
        # Admit the replay only if every observed packet fits it.
        assembly = max(2 * width, align(RAW_BYTES + 2, width))
        if inventory["live_assembly"] <= assembly + int(carry_byte):
            reused_peak = candidate["settled"] + max(
                slots * RAW_BYTES + assembly,
                2 * RAW_BYTES + 2 * width,
            )
    return dict(line_bytes=width, rows=rows, control_ticks=control, stream=stream,
                inventory=inventory, reserved_peak=peak, fits=peak <= ARENA,
                reused_assembly_peak=reused_peak,
                fits_reused_assembly=reused_peak is not None and reused_peak <= ARENA,
                **candidate)


def analyze(source, archived):
    reference = next(row for row in archived if row["packed"] and row["traversal"] == "K-major"
                     and row["slots"] == 2 and row["backing_rate"] == 4)
    previous = make_calendar(source, prepare(source), "K-major", 4, True, 2, "slab")
    assert previous == reference
    raw = min((row for row in archived if not row["packed"] and row["backing_rate"] == 4),
              key=lambda row: row["finish"])
    by_width = []
    for width in LINE_WIDTHS:
        choices = []
        for rows in SLAB_SIZES:
            prepared = prepare(source, slab_rows=rows, line_bytes=width)
            for traversal in ("K-major", "row-major"):
                for slots in (1, 2):
                    for control in (0, 1):
                        choices.append(schedule(source, prepared, width, rows, traversal, slots,
                                                control, reference))
        frozen = next(row for row in choices if row["rows"] == ROWS
                      and row["traversal"] == "K-major" and row["slots"] == 2
                      and row["control_ticks"] == 1)
        prepared = prepare(source, line_bytes=width, across_panels=True)
        for slots in (1, 2):
            for control in (0, 1):
                choices.append(schedule(source, prepared, width, ROWS, "K-major", slots,
                                        control, reference, stream=True))
        sequential = next(row for row in choices if row["stream"] and row["slots"] == 2
                          and row["control_ticks"] == 1)
        feasible = [row for row in choices if row["fits"] and row["control_ticks"] == 1]
        best = min(feasible, key=lambda row: (row["finish"], row["reserved_peak"]), default=None)
        shared = [row for row in choices if row["fits_reused_assembly"]
                  and row["control_ticks"] == 1]
        best_shared = min(shared, key=lambda row: (row["finish"], row["reused_assembly_peak"]),
                          default=None)
        by_width.append(dict(width=width, frozen=frozen, sequential=sequential, best=best,
                             best_shared=best_shared, candidates=choices))
    return dict(reference=reference, raw_backing=raw, widths=by_width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = SOURCE.read_bytes()
    archived = json.loads(prior)
    offsets = [row["offset"] for row in archived["cohorts"]]
    inputs, capture = exact_source(offsets)
    other, independent = independent_source()
    cases = []
    for offset, source, control in zip(offsets, inputs, archived["cohorts"], strict=True):
        cases.append(dict(offset=offset, **analyze(source, control["cases"])))
    cases.append(dict(offset="held block", **analyze(other, archived["transfer"])))
    output = dict(arena=ARENA, capture=capture, independent=independent,
                  reference_sha256=sha256(prior).hexdigest(), cases=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for case in cases:
        for record in case["widths"]:
            policy = record["frozen"]
            stream = record["sequential"]
            best = record["best"]
            shared = record["best_shared"]
            print(case["offset"], record["width"], (policy["reserved_peak"], policy["finish"]),
                  (stream["reserved_peak"], stream["finish"]),
                  None if best is None else (best["stream"], best["rows"], best["slots"], best["finish"]),
                  None if shared is None else (shared["reused_assembly_peak"], shared["slots"], shared["finish"]))


if __name__ == "__main__":
    main()
