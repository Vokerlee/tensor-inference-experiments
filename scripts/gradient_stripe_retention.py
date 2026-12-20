"""Choose exact retention by row group or physical K stripe, with an exact early reader."""

import argparse
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/statistics"
TRANSFER = REPORTS / "2026-12-18-shared-activation-hint-transfer"
GROUPS = 12
ROWS = 4
STRIPES = 3
K = 256
COUNT = 1 << GROUPS
FULL = COUNT - 1
TOLERANCE = 128
PORT = 32
VECTOR = 128
ARENA = 58_584


def load_transfer():
    spec = importlib.util.spec_from_file_location("gradient_transfer", TRANSFER / "replay.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_report(path):
    with ZipFile(path) as evidence:
        return json.loads(gzip.decompress(evidence.read("report.json.gz")))


def ceil_div(value, divisor):
    return -(-value // divisor)


def score_tables(shared, model, source, errors, gradients):
    reference = shared.group_gram([[(1, x, g)] for x, g in zip(source, gradients, strict=True)], model.dot)
    scales = [shared.quadratic(reference, support) for support in shared.SUPPORTS]
    assert min(scales) > 0
    supports = [sum(1 << g for g in support) for support in shared.SUPPORTS]
    tables = []
    for stripe in range(STRIPES):
        start = stripe * K
        residual = shared.group_gram(
            [[(1, e[start:start + K], g)] for e, g in zip(errors, gradients, strict=True)], model.dot)
        extrema = [0] * COUNT
        for mask in range(1, COUNT):
            remaining = mask & (mask - 1)
            first = (mask ^ remaining).bit_length() - 1
            rest = remaining
            cross = 0
            while rest:
                bit = rest & -rest
                cross += residual[first][bit.bit_length() - 1]
                rest ^= bit
            extrema[mask] = extrema[remaining] + residual[first][first] + 2 * cross
        assert min(extrema) >= 0
        tables.append([
            tuple(extrema[support & ~m] * TOLERANCE**2 for support in supports)
            for m in range(COUNT)
        ])
    # Check that summing stripe contributions preserves the original
    # squared Frobenius error for entire-row choices.
    residual = shared.group_gram([[(1, e, g)] for e, g in zip(errors, gradients, strict=True)], model.dot)
    for mask in (0, FULL, 0x555, 0x129):
        for index, support in enumerate(shared.SUPPORTS):
            compressed = tuple(i for i in support if not mask & (1 << i))
            assert sum(t[mask][index] for t in tables) == shared.quadratic(residual, compressed) * TOLERANCE**2
    return scales, tables


def passes(layout, quality):
    scales, tables = quality
    return sum(sum(table[mask][j] for table, mask in zip(tables, layout, strict=True)) <= ref
               for j, ref in enumerate(scales))


def price(layout, raw, compact, whole_transition, *, before=None, reveal=0):
    occupied = peak = 0
    exact = 0
    for group in range(GROUPS + 1):
        if before is not None and group == reveal:
            demoted = sum(((a & ~b) & ((1 << reveal) - 1)).bit_count()
                          for a, b in zip(before, layout, strict=True))
            for _ in range(demoted):
                peak = max(peak, occupied + compact)
                occupied -= raw - compact
        if group == GROUPS:
            break
        stored = before if before is not None and group < reveal else layout
        raw_count = sum(bool(mask & (1 << group)) for mask in stored)
        encoded_count = STRIPES - raw_count
        occupied += STRIPES * raw
        peak = max(peak, occupied)
        # Exact FC2 consumes the group before retirement. Compare
        # whole-group out-of-place packing and stripe retirement.
        if whole_transition:
            peak = max(peak, occupied + encoded_count * compact)
            occupied -= encoded_count * (raw - compact)
        else:
            for _ in range(encoded_count):
                peak = max(peak, occupied + compact)
                occupied -= raw - compact
        exact += sum(bool(mask & (1 << group)) for mask in layout)
    encoded = GROUPS * STRIPES - exact
    assert occupied == exact * raw + encoded * compact
    common = GROUPS * ceil_div(STRIPES * raw, PORT)
    row_read = ceil_div(raw, PORT)
    # Charge each physical stripe separately, including rounding up its
    # scale bytes to the modeled transfer granularity.
    write_and_read = 0
    for group in range(GROUPS):
        widths = [raw if mask & (1 << group) else compact for mask in layout]
        # Encoded stripe scale metadata is read once ahead of the two K128
        # halves at the gradient input stage.
        write_and_read += sum(ceil_div(w, PORT) for w in widths if w == raw)
        write_and_read += 2 * sum(ceil_div(w, PORT) for w in widths if w == compact)
    ticks = common + encoded * row_read + write_and_read + encoded * 2 * ceil_div(ROWS * K, VECTOR)
    return dict(peak=peak, serial=ticks, exact_packets=exact)


def enumerate_layouts():
    # Rectangular whole-feature/whole-row continuation, with no numerical
    # feedback or runtime hint. Each option retains all stripes for R and
    # all groups for S, equivalent to a small pair of static masks.
    return sorted({
        tuple(FULL if stripe_set & (1 << s) else rows for s in range(STRIPES))
        for stripe_set in range(1 << STRIPES)
        for rows in range(COUNT)
    })


def choose(layouts, quality, costs, queries, group_only=False):
    candidates = []
    for layout in layouts:
        if group_only and len(set(layout)) != 1:
            continue
        if all(passes(layout, record) == queries for record in quality):
            candidates.append((layout, costs[layout]))
    assert candidates
    by_peak = min(candidates, key=lambda x: (x[1]["peak"], x[1]["serial"], x[0]))
    fast = min((row for row in candidates if row[1]["peak"] <= ARENA),
               key=lambda x: (x[1]["serial"], x[1]["peak"], x[0]), default=None)

    def brief(row):
        return None if row is None else dict(layout=row[0], **row[1])

    return dict(minimum=brief(by_peak), fastest=brief(fast), legal=len(candidates))


def first_changed_output(layout, model, matrix, source, errors):
    for i, vector in enumerate(errors):
        group = i // ROWS
        # Ablation: bypass the raw FC2 read and use the exact same
        # activation reconstruction as the late reader.
        perturbation = [x if not layout[k // K] & (1 << group) else 0
                        for k, x in enumerate(vector)]
        for j, weight in enumerate(matrix):
            delta = model.dot(weight, perturbation)
            if delta:
                return dict(row=i, column=j, exact_integer_delta=str(delta),
                            common_reference=str(model.dot(weight, source[i])))
    return None


def oracle_packets(quality):
    """Minimum exact packet count for each disclosed single late query."""
    scales, tables = quality
    output = []
    for column, bound in enumerate(scales):
        totals = [0]
        for table in tables:
            minima = [None] * (GROUPS + 1)
            for mask, row in enumerate(table):
                count = mask.bit_count()
                value = row[column]
                if minima[count] is None or value < minima[count]:
                    minima[count] = value
            totals = [min(totals[i] + minima[used - i]
                          for i in range(max(0, used - GROUPS), min(used + 1, len(totals))))
                      for used in range(len(totals) + GROUPS)]
        output.append(next(i for i, cost in enumerate(totals) if cost <= bound))
    return output


def run():
    transfer = load_transfer()
    release, frozen = transfer.previous()
    shared, capture = release.previous()
    model = shared.load()
    offsets = transfer.OFFSETS
    rows = [(offset + i * (transfer.ROW_COUNT - 1) // (transfer.SIZE - 1)) % transfer.ROW_COUNT
            for offset in offsets for i in range(transfer.SIZE)]
    assert len(rows) == len(set(rows))
    matrix, source, bias, _, metadata = model.captured(
        json.loads(model.PROTOCOL.read_text()), selected_rows=rows)
    raw, compact = (ROWS * model.storage(bits, K) for bits in (16, 8))
    assert raw * STRIPES == capture["widths"]["8"]["raw_bytes"]
    assert compact * STRIPES == capture["widths"]["8"]["compact_bytes"]
    assert frozen["arena"] == ARENA
    layouts = enumerate_layouts()
    costs = {layout: price(layout, raw, compact, False) for layout in layouts}
    qs = []
    losses = (lambda y: y, transfer.contrast_gradient)
    witness = {}
    for i, offset in enumerate(offsets):
        cohort = source[i * transfer.SIZE:(i + 1) * transfer.SIZE]
        errors = [model.encoded(row, 8) for row in cohort]
        outputs = [[model.dot(w, row) + b for w, b in zip(matrix, bias, strict=True)] for row in cohort]
        for loss in losses:
            qs.append(score_tables(shared, model, cohort, errors, [loss(y) for y in outputs]))
        if i == 0:
            witness = cohort, errors
    queries = len(shared.SUPPORTS)
    fitted = {name: choose(layouts, qs[:2], costs, queries, group_only)
              for name, group_only in (("row", True), ("stripe", False))}
    common = {name: choose(layouts, qs[2:], costs, queries, group_only)
              for name, group_only in (("row", True), ("stripe", False))}
    previous = load_report(TRANSFER / "evidence.zip")
    # Retain exact source groups during FC2. Use the same fixed row-format
    # layouts to reproduce the earlier strict whole-group capacity result.
    whole_layouts = [(mask,) * STRIPES for mask in range(COUNT)]
    whole_costs = {layout: price(layout, raw, compact, True) for layout in whole_layouts}
    whole = choose(whole_layouts, qs[2:], whole_costs, queries, True)
    previous_both = previous["summary"]["common_both_losses"]
    expected = previous_both["fixed"]["peak"]
    assert whole["minimum"]["peak"] == expected, (whole["minimum"], expected)
    hint = previous_both["equal_arena_advantage"]
    pair = [(mask,) * STRIPES for mask in hint["masks"]]
    union = tuple(a | b for a, b in zip(*pair, strict=True))
    hint_strips = [price(layout, raw, compact, False, before=union, reveal=transfer.REVEAL)
                   for layout in pair]
    marker = sum(1 << i for i, support in enumerate(shared.SUPPORTS) if 0 in support)
    for scales, tables in qs[2:]:
        assert all(sum(table[mask][j] for table, mask in zip(tables, pair[0 if marker & (1 << j) else 1],
                                                            strict=True)) <= bound
                   for j, bound in enumerate(scales))
    shared_witness = first_changed_output(common["stripe"]["minimum"]["layout"], model, matrix, *witness)
    assert shared_witness is not None

    held = {}
    for name, family in fitted.items():
        local = {}
        for mode, result in family.items():
            if mode != "legal" and result is not None:
                layout = result["layout"]
                local[mode] = dict(passes=[passes(layout, quality) for quality in qs[2:]],
                                   early_if_shared=first_changed_output(layout, model, matrix, *witness))
        held[name] = local
    return dict(status="complete", protocol=metadata, raw=raw, compact=compact, cohorts=offsets,
                layouts=len(layouts), fit=fitted, held=held, common=common, whole=whole,
                common_including_fit=choose(layouts, qs, costs, queries),
                common_if_shared=shared_witness, matched_hint_stripes=hint_strips,
                late_oracle_packets=[oracle_packets(quality) for quality in qs[2:]],
                previous_sha256=sha256((TRANSFER / "evidence.zip").read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for mode in ("fit", "held", "common", "whole"):
        print(mode, json.dumps(output[mode], sort_keys=True))


if __name__ == "__main__":
    main()
