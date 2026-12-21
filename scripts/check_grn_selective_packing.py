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
    for head, tail in product(range(rows - 1), repeat=2):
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
    """Admit each arrived record without borrowing capacity from later inputs."""
    rows = len(sizes) // 2
    assert not any(mask[i] for i in (0, 1, rows, rows + 1))
    fixed = 64 + 2 * len(raw)
    packed = [0, 0]
    raw_live = 0
    spills = []
    for i, (narrow, wide, selected) in enumerate(zip(sizes, raw, mask, strict=True)):
        phase, row = divmod(i, rows)
        # Keep the first two whole rows local after the barrier. Their 1,536 B
        # pay for both outstanding output leases as they are retired.
        due_raw = 2 * TAIL_BYTES if phase == 0 else max(0, 1 - row) * TAIL_BYTES
        workspace = 6 * 256 if phase == 0 else ROW_BYTES
        compact = selected and narrow < wide
        payload = narrow if compact else wide
        next_packed = packed.copy()
        next_packed[phase] += payload if compact else 0
        next_raw = raw_live + (0 if compact else payload)
        live = next_raw + sum(align(end, 32) for end in next_packed)
        if fixed + live + due_raw + workspace <= BUDGET:
            raw_live = next_raw
            packed = next_packed
        else:
            assert row >= 2
            spills.append(i)
    return spills


def execute(sizes, raw, mask, mode, *, spills=(), root=2):
    model = LosslessReplay(sizes, [s < w for s, w in zip(sizes, raw, strict=True)],
                           mode, 8, root, True, mask=mask, spill_indices=spills)
    run = model.execute()
    return dict(run, spill_bytes=2 * sum(raw[i] for i in spills), spill_count=len(spills),
                early_decode=model.decoded_first)


def raw_backing_controls(raw, rate):
    rows = len(raw) // 2
    excess = sum(raw) + ROW_BYTES - BUDGET
    choices = []
    for heads in range(excess // HEAD_BYTES + 1):
        tails = -(-(excess - heads * HEAD_BYTES) // TAIL_BYTES)
        indices = [*range(rows - heads, rows), *range(2 * rows - tails, 2 * rows)]
        model = LosslessReplay(raw, [False] * len(raw), "raw", 8, 2, True,
                               backing=rate, spill_indices=indices, prefetch_raw=True)
        run = model.execute()
        assert run["peak"] <= BUDGET
        choices.append(dict(run, heads_spilled=heads, tails_spilled=tails,
                            spill_bytes=2 * sum(raw[i] for i in indices)))
    return min(choices, key=lambda row: (row["first_full"], row["finish"], row["spill_bytes"]))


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
        assert all(align(size, 256) == wide for size, wide in zip(sizes, raw, strict=True))
        packed_ref = source["traces"]["dense-early/2/1"]
        parent = LosslessReplay(sizes, [True] * len(sizes), "dense-early", 8, 2, True).execute()
        assert all(parent[key] == packed_ref[key] for key in ("first_full", "finish", "peak"))
        paid_raw = execute(raw, raw, [False] * len(sizes), "raw")
        # Give away the first row's three destination reads as well as decode.
        free_first_read = ROW_BYTES // 256
        serial = packing_bound(sizes, raw, target)
        guard = budget_spill(sizes, raw, choice[-1])
        trials = {mode: execute(sizes, raw, choice[-1], mode)
                  for mode in ("selective", "selective-early", "selective-inplace")}
        fallback = execute(sizes, raw, choice[-1], "selective-inplace", spills=guard)
        stress = budget_spill(raw, raw, choice[-1])
        stress_fallback = execute(raw, raw, choice[-1], "selective-inplace", spills=stress)
        assert fallback["peak"] <= BUDGET and stress_fallback["peak"] <= BUDGET
        results.append(dict(block=source["block"], minimum_encoder_ticks=serial,
                            optimistic_first_output=paid_raw["first_full"] + serial - free_first_read,
                            frozen=trials, fallback=fallback, raw_size_stress=stress_fallback))
    args.output.write_text(json.dumps(dict(archive_sha256=sha256(blob).hexdigest(),
                                           cap=BUDGET, training_choice=choice[:4],
                                           minimum_savings_bytes=target, cases=results, raw_backing={rate: raw_backing_controls(raw, rate)
                                                                     for rate in (32, 256)}),
                                     sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
