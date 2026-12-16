"""Independently replay reads and check deadline optimality with EDF."""

import argparse
from collections import Counter
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-bank-deadlines-20261216/protocol.json"
TRANSFORM = (
    (1, 0, -1, 0),
    (0, 1, 1, 0),
    (0, -1, 1, 0),
    (0, 1, 0, -1),
)


def construct(row, protocol):
    size, channels, width = (row[key] for key in ("size", "channels", "width"))
    bundles = protocol["bank_bundles"]
    chunks = channels // protocol["values_per_word"]
    capacity = width // protocol["values_per_word"]
    use, bank, released = {}, {}, {}
    writes = [set() for _ in range(bundles)]
    base = 0
    for y in range(size):
        for x in range(size):
            load = Counter()
            for chunk in range(chunks):
                word = (y, x, chunk)
                offset = 0 if row["layout"] == "channel" else y + x
                physical_bank = (offset + chunk) % bundles
                bank[word] = physical_bank
                slot = base + load[physical_bank]
                writes[physical_bank].add(slot)
                released[word] = slot + 1
                load[physical_bank] += 1
                use[word] = []
            base += max(load.values())

    issue = references = 0

    def request(words):
        nonlocal issue, references
        for word in words:
            use[word].append(issue * row["gap"])
            references += 1
        issue += 1

    for ty in range((size - 2) // 2):
        for tx in range((size - 2) // 2):
            y, x = 2 * ty, 2 * tx
            if row["lowering"] == "im2col":
                for dy in range(2):
                    for dx in range(2):
                        first = 0
                        for taps in row.get("tap_groups", (9,)):
                            end = first + taps * chunks
                            for panel in range(first, end, capacity):
                                indices = range(panel, min(panel + capacity, end))
                                request((y + dy + index // chunks // 3,
                                         x + dx + index // chunks % 3,
                                         index % chunks) for index in indices)
                            first = end
                        assert first == 9 * chunks
            else:
                for a in range(4):
                    for b in range(4):
                        count = (chunks + capacity - 1) // capacity
                        for panel in range(count):
                            request((y + dy, x + dx, chunk)
                                    for dy in range(4) for dx in range(4)
                                    if TRANSFORM[a][dy] and TRANSFORM[b][dx]
                                    for chunk in range(panel * capacity,
                                                       min((panel + 1) * capacity, chunks)))
    return use, bank, released, writes, issue, references


def max_in_suffix(windows, forbidden, cut):
    """Match as many unit reads as possible from cut onward, with EDF."""
    if not windows:
        return 0
    jobs = sorted(windows)
    end = max(deadline for _, deadline in jobs)
    queue = []
    at = matched = 0
    for slot in range(cut, end + 1):
        while at < len(jobs) and jobs[at][0] <= slot:
            heappush(queue, jobs[at][1])
            at += 1
        while queue and queue[0] < slot:
            heappop(queue)
        if queue and slot not in forbidden:
            heappop(queue)
            matched += 1
    return matched


def audit(row, protocol):
    use, bank, release, writes, issues, refs = construct(row, protocol)
    start = row["startup"]
    assert row["issue_count"] == issues
    assert row["last_issue"] == start + (issues - 1) * row["gap"]
    assert row["total_references"] == refs
    assert row["unique_words"] == len(use) == len(row["read_slots"])
    by_bank = [[] for _ in writes]
    used = [set() for _ in writes]
    live_changes = Counter()
    forbidden = writes if row["port"] == "1p" else [set() for _ in writes]
    for word, slot in zip(sorted(use), row["read_slots"], strict=True):
        bundle = bank[word]
        deadline = start + use[word][0] - 1
        assert release[word] <= slot <= deadline
        assert slot not in forbidden[bundle] and slot not in used[bundle]
        used[bundle].add(slot)
        by_bank[bundle].append((release[word], deadline))
        live_changes[slot + 1] += 1
        live_changes[start + use[word][-1]] -= 1
    peak = live = peak_stamp = 0
    for stamp, change in sorted(live_changes.items()):
        live += change
        if live > peak:
            peak, peak_stamp = live, stamp
    assert live == 0 and peak == row["peak_words"]

    # Every feasible schedule at this launch must place every read. One
    # failed bank at the preceding launch is a certificate of minimality.
    assert start > 0
    assert any(max_in_suffix([(release, deadline - 1) for release, deadline in windows],
                             blocked, 0) < len(windows)
               for windows, blocked in zip(by_bank, forbidden, strict=True))
    cuts = {0, start, peak_stamp, row["last_issue"] // 2, row["last_issue"]}
    if row["size"] == 6 and row["channels"] == 64:
        cuts.update(range(row["last_issue"] + 1))
    for slots, windows, blocked in zip(used, by_bank, forbidden, strict=True):
        for cut in cuts:
            assert sum(slot >= cut for slot in slots) == max_in_suffix(windows, blocked, cut)
    return len(cuts)


def require_rejection(row, protocol, **edits):
    try:
        audit(row | edits, protocol)
    except AssertionError:
        return
    raise AssertionError(f"Corrupted witness accepted: {tuple(edits)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    report = json.loads((args.directory / "schedule.json").read_bytes())
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    keys = ("size", "channels", "layout", "port", "width", "gap", "lowering")
    inputs = ("input_sizes", "channels", "layouts", "ports", "reduction_widths", "issue_gaps")
    expected = set(product(*(protocol[key] for key in inputs), ("im2col", "winograd")))
    rows = report["cases"]
    assert {tuple(row[key] for key in keys) for row in rows} == expected
    assert len(rows) == len(expected)
    cuts = sum(audit(row, protocol) for row in rows)
    first = rows[0]
    require_rejection(first, protocol, startup=first["startup"] + 1,
                      last_issue=first["last_issue"] + 1,
                      read_slots=[slot + 1 for slot in first["read_slots"]])
    require_rejection(first, protocol, peak_words=first["peak_words"] + 1)
    require_rejection(first, protocol, read_slots=[0, *first["read_slots"][1:]])
    outcomes = Counter()
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        assert tuple(left[key] for key in keys[:-1]) == tuple(right[key] for key in keys[:-1])
        assert (left["lowering"], right["lowering"]) == ("im2col", "winograd")
        for field in ("issue_count", "startup", "last_issue", "peak_words"):
            a, b = left[field], right[field]
            winner = "im2col" if a < b else "winograd" if b < a else "tie"
            outcomes[f"{field}/{winner}"] += 1
    result = dict(cases=len(rows), evaluated_suffix_cuts=cuts, rejected_corruptions=3,
                  pairs=len(rows) // 2, outcomes=dict(sorted(outcomes.items())))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
