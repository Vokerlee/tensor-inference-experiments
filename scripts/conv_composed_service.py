"""Compose source-bank deadlines with finite ordered tile service."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_bank_deadlines import bank_of, cache_peak, input_stream, latest


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-composed-service-20261216/protocol.json"
STAGES = ("prepare", "send", "matrix", "return", "inverse", "emit", "receive")


def ceil_div(numerator, divisor):
    return (numerator + divisor - 1) // divisor


def source(size, chunks, bundles, layout, port):
    released, occupied = input_stream(size, chunks, bundles, layout)
    jobs = [[] for _ in occupied]
    needed_by = {}
    expiry = {}
    tiles = list(product(range(0, size - 2, 2), repeat=2))
    for tile, (y, x) in enumerate(tiles):
        for i, j, chunk in product(range(4), range(4), range(chunks)):
            word = (y + i, x + j, chunk)
            needed_by.setdefault(word, tile)
            expiry[word] = tile
    for word, tile in needed_by.items():
        jobs[bank_of(word, bundles, layout)].append((tile, released[word], word))

    completion = [0] * len(tiles)
    for bank, items in enumerate(jobs):
        pending = set(items)
        slot = min(release for _, release, _ in items) if items else 0
        while pending:
            available = [item for item in pending if item[1] <= slot]
            if available and (port == "1r1w" or slot not in occupied[bank]):
                item = min(available)
                pending.remove(item)
                completion[item[0]] = max(completion[item[0]], slot + 1)
            slot += 1
    for index in range(1, len(completion)):
        completion[index] = max(completion[index], completion[index - 1])
    return completion, jobs, expiry, occupied


def recipe(channels, chunks, width, engine, transform, vector, mode):
    direct = mode == "direct"
    local = mode == "winograd_local"
    reductions = ceil_div(channels if not direct else 9 * channels, width)
    issues = (4 if direct else 16) * reductions
    preparing = issues + (0 if direct else ceil_div(32 * chunks, transform))
    returns = 4 if direct else 16
    return issues, (
        ("prepare", preparing),
        ("link", issues),
        ("matrix", issues * engine),
        ("internal" if local else "link", 2 * returns),
        ("vector", 0 if direct else ceil_div(24, vector)),
        ("link", 8 if local else 0),
        ("receiver", 4),
    )


def fixed_service(ready, stages):
    timeline = [[None] * len(STAGES) for _ in ready]
    free = Counter()
    # Ascending (tile + stage, stage) has all tile dependencies upstream.
    order = sorted(product(range(len(ready)), range(len(STAGES))),
                   key=lambda item: (sum(item), item[1]))
    for tile, stage in order:
        earliest = ready[tile] if stage == 0 else timeline[tile][stage - 1][1]
        resource, duration = stages[stage]
        start = max(earliest, free[resource]) if duration else earliest
        end = start + duration
        if duration:
            free[resource] = end
        timeline[tile][stage] = (start, end)
    return timeline


def peak(events):
    delta = Counter()
    for start, end, size in events:
        delta[start] += size
        delta[end] -= size
    current = largest = 0
    for stamp in sorted(delta):
        current += delta[stamp]
        largest = max(largest, current)
    assert current == 0
    return largest


def inventory(timeline, issues, mode, weight_bytes, channels):
    args, local, receiving = [], [], []
    direct = mode == "direct"
    local_inverse = mode == "winograd_local"
    raw = 512 * (4 if direct else 16)
    for prep, send, matrix, back, inverse, emit, receiver in timeline:
        args.append((prep[0], matrix[1], 256 * issues))
        # Capture the source patch at prepare start. Winograd also reserves
        # a separate 32-bit 4x4 array for the separable transform intermediate.
        args.append((prep[0], prep[1], 16 * channels * 4 * (1 if direct else 2)))
        # Reserve a slab for all completed K sums from the start of
        # matrix service. Raw stays live until the last consuming stage.
        local.append((matrix[0], inverse[1] if local_inverse else back[1], raw))
        if local_inverse:
            local.append((inverse[0], emit[1], 4 * 512))
        if mode == "winograd_external":
            receiving.append((back[0], inverse[1], raw))
        output_start = emit[0] if local_inverse else back[0] if direct else inverse[0]
        receiving.append((output_start, receiver[1], 4 * 512))
    return dict(argument_bytes=weight_bytes + peak(args), result_bytes=peak(local),
                receiving_bytes=peak(receiving))


def evaluate(case, prepared, protocol):
    size, channels, layout, port, width, engine, transform, vector = case
    ready, jobs, expiry, occupied = prepared
    chunks = channels // protocol["values_per_word"]
    rows = []
    for mode in ("direct", "winograd_external", "winograd_local"):
        issues, stages = recipe(channels, chunks, width, engine, transform, vector, mode)
        timeline = fixed_service(ready, stages)
        start = [tile[0][0] for tile in timeline]
        remapped = [[(start[tile], release, word) for tile, release, word in bank] for bank in jobs]
        reads = latest(remapped, occupied, 0, port == "1p")
        assert reads is not None
        rhs_panels = issues // 4 if mode == "direct" else issues
        weights = rhs_panels * protocol["rhs_bytes_per_panel"]
        byte_peaks = inventory(timeline, issues, mode, weights, channels)
        fits = (byte_peaks["argument_bytes"] <= protocol["argument_bytes"]
                and byte_peaks["result_bytes"] <= protocol["result_bytes"])
        rows.append(dict(mode=mode, issues_per_tile=issues,
                         first=timeline[0][-1][1], last=max(tile[-1][1] for tile in timeline),
                         source_words=cache_peak(reads, {word: start[tile] for word, tile in expiry.items()}, 0),
                         resident_rhs_bytes=weights, fits=fits,
                         **byte_peaks, timeline=timeline,
                         read_slots=[reads[word] for word in sorted(reads)]))
    return dict(condition=case, ready=ready, paths=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    source_grid = ("input_sizes", "channels", "layouts", "ports")
    target_grid = ("reduction_widths", "matrix_slots_per_issue",
                   "preparation_adds_per_slot", "inverse_adds_per_slot")
    cases = []
    for condition in product(*(protocol[key] for key in source_grid)):
        size, channels, layout, port = condition
        prepared = source(size, channels // protocol["values_per_word"],
                          protocol["bank_bundles"], layout, port)
        for settings in product(*(protocol[key] for key in target_grid)):
            cases.append(evaluate(condition + settings, prepared, protocol))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "schedule.json").write_text(json.dumps({
        "protocol_sha256": sha256(raw).hexdigest(),
        "cases": cases,
    }, separators=(",", ":")) + "\n")
    print(f"Composed {len(cases)} tile source and receiver comparisons", flush=True)


if __name__ == "__main__":
    main()
