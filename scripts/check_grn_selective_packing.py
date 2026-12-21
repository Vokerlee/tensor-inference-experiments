"""Bound the first-output return of selectively retaining exact compact GRN rows."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_grn_lossless_root_barrier import HEAD_BYTES, ROOT, ROW_BYTES, TAIL_BYTES, LosslessReplay, align


ARCHIVE = ROOT / "reports/statistics/2026-12-21-grn-lossless-root-barrier/result.json.gz"
BUDGET = 40 * 1024


def packing_bound(sizes, raw, target):
    """Minimum serialized encoding and append work at a required free-byte count."""
    frontier = {0: 0}
    for size, wide in zip(sizes, raw, strict=True):
        cost = 1 + wide // 256
        saved = wide - size
        for work, prior in tuple(frontier.items()):
            total = work + cost
            frontier[total] = max(frontier.get(total, 0), prior + saved)
    return min(work for work, saved in frontier.items() if saved >= target)


def suffix_menu(sizes, raw):
    """Select fixed suffix lengths without deciding which actual rows are favorable."""
    rows = len(sizes) // 2
    for head, tail in product(range(rows + 1), repeat=2):
        mask = [i >= rows - length for length in (head, tail) for i in range(rows)]
        usage = 0
        for phase in (0, 1):
            sl = slice(phase * rows, (phase + 1) * rows)
            packed = sum(size for size, on in zip(sizes[sl], mask[sl], strict=True) if on)
            uncompressed = sum(size for size, on in zip(raw[sl], mask[sl], strict=True) if not on)
            usage += align(packed, 32) + uncompressed
        # The whole retained front is live when the first row starts normalization.
        usage += 2 * len(sizes) + 64 + ROW_BYTES
        work = 3 * head + 2 * tail
        if usage <= BUDGET:
            yield work, usage, head, tail, mask


def budget_spill(sizes, raw, mask):
    """Reserve each arriving record, spilling if its local reservation cannot fit."""
    rows = len(sizes) // 2
    # Cover source scratch, normalized row, one output, an early-decode row
    # and both possible end-line losses. Nothing downstream is needed to admit.
    spare = 6 * 256 + ROW_BYTES * 2 + 512 + 64 + 64 + 2 * len(raw)
    remaining = BUDGET - spare
    spills = []
    for i, (narrow, wide, selected) in enumerate(zip(sizes, raw, mask, strict=True)):
        cost = narrow if selected else wide
        if cost <= remaining:
            remaining -= cost
        else:
            spills.append(i)
    assert rows * 2 == len(raw)
    return spills


def execute(sizes, raw, mask, mode, *, spills=(), root=2):
    run = LosslessReplay(sizes, [s < w for s, w in zip(sizes, raw, strict=True)],
                         mode, 8, root, True, mask=mask, spill_indices=spills).execute()
    return dict(run, spill_bytes=2 * sum(raw[i] for i in spills), spill_count=len(spills))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    blob = ARCHIVE.read_bytes()
    sources = [case for case in json.loads(gzip.decompress(blob))["cases"] if case["alignment"] == 1]
    raw = [HEAD_BYTES] * 63 + [TAIL_BYTES] * 63
    target = sum(raw) + ROW_BYTES + 2 * len(raw) + 64 - BUDGET
    training = sources[0]["sizes"]
    choice = min(suffix_menu(training, raw), key=lambda x: x[:2])
    results = []
    for source in sources:
        sizes = source["sizes"]
        paid_raw = 2572
        # Preserve normal service and grant zero decode overhead or port stalls.
        serial = packing_bound(sizes, raw, target)
        guard = budget_spill(sizes, raw, choice[-1])
        trials = {mode: execute(sizes, raw, choice[-1], mode)
                  for mode in ("selective", "selective-early")}
        fallback = execute(sizes, raw, choice[-1], "selective", spills=guard)
        stress = budget_spill(raw, raw, choice[-1])
        stress_fallback = execute(raw, raw, choice[-1], "selective", spills=stress)
        assert fallback["peak"] <= BUDGET and stress_fallback["peak"] <= BUDGET
        results.append(dict(block=source["block"], minimum_encoder_ticks=serial,
                            optimistic_first_output=paid_raw + serial,
                            frozen=trials, fallback=fallback, raw_size_stress=stress_fallback))
    args.output.write_text(json.dumps(dict(archive_sha256=sha256(blob).hexdigest(),
                                           cap=BUDGET, training_choice=choice[:4],
                                           minimum_savings_bytes=target, cases=results),
                                     sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
