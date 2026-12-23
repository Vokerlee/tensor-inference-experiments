"""Falsify a two-bank retiming rule on explicit line requests."""

import argparse
import json
from itertools import product
from pathlib import Path

from glu_residency import build_trace
from projection_frontier import verify_frontier


def stage(word: str, phase: int):
    """Emit (RES read, ARG write, ARG read, slot) for each forwarded line."""
    demand = [t for t, token in enumerate(word) if token == "R"]
    # Negative times are the last beats of an alternating RHS program.
    bank = {-3: phase, -2: 1 - phase}
    bank.update((t, int(ch)) for t, ch in enumerate(word) if ch in "01")
    until = [-10] * 4
    for i, t in enumerate(demand):
        acquire = i - 4 if i < 2 else demand[i - 2]
        write = acquire + 1
        slot = next(j for j, free in enumerate(until)
                    if free < write and j % 2 != bank.get(write))
        bank[t] = slot % 2
        until[slot] = t
        yield acquire, write, t, slot


def replay(word: str, phase: int) -> int:
    """Check timed ownership without relying on the allocator's bank table."""
    request = [t for t, ch in enumerate(word) if ch == "R"]
    writes = {}
    reads = {}
    occupied = {(-3, phase), (-2, phase ^ 1)}
    occupied.update((t, int(ch)) for t, ch in enumerate(word) if ch in "01")
    fetched = set()
    for i, (src, put, get, slot) in enumerate(stage(word, phase)):
        assert 0 <= slot < 4 and src + 1 == put < get == request[i]
        assert src in (-4, -3) or word[src] == "R"
        assert src not in fetched and put not in writes and get not in reads
        fetched.add(src)
        for t in (put, get):
            key = t, slot % 2
            assert key not in occupied
            occupied.add(key)
        writes[put] = slot, i
        reads[get] = slot, i
    live = {}
    peak = 0
    assert len(request) == len(reads)
    for t in sorted(writes.keys() | reads.keys()):
        if t in reads:
            slot, expected = reads[t]
            assert live.pop(slot) == expected
        if t in writes:
            slot, value = writes[t]
            assert slot not in live
            live[slot] = value
        peak = max(peak, len(live))
    assert not live
    return peak


def all_words():
    words = peak = 0
    for length in range(9):
        for letters in product("_01R", repeat=length):
            for phase in (0, 1):
                peak = max(peak, replay("".join(letters), phase))
                words += 1
    return {"word_color_pairs": words, "peak_records": peak}


def first_possible(deadlines, release: int, banks: int) -> bool:
    """Independent tiny feasibility test. Permit arbitrary earlier read order."""
    from itertools import permutations

    # Last two RHS program opportunities for RES prefetch, then demand ticks.
    eligible = [t for t in (-4, -3, *deadlines) if t >= release]
    for fetch in permutations(eligible, len(deadlines)):
        # Relax the copy engine by allowing deferred staging writes.
        choices = [range(src + 1, use) for src, use in zip(fetch, deadlines, strict=True)]
        for put in product(*choices):
            if len(set(put)) != len(put):
                continue
            if banks == 1 and set(put) & set(deadlines):
                continue
            return True
    return False


def archived_streams(extra_slots: int) -> dict:
    trace = build_trace(1024, 32, bits=8)
    arg = trace.cache_lines - extra_slots
    surplus = 8192 - 2048 - 4
    x = 9 * trace.rows
    in_result = x - arg
    z = surplus - in_result
    assert 0 < z < 43 * 264
    peak = streams = routed = total = active = 0
    for name, start, end in trace.phases:
        lines = [event - 1 for event in trace.events[start:end] if event > 0]
        if name.startswith("producer"):
            assert lines == list(range(x))
            sizes = [trace.rows] * 9
            origin, count = 0, in_result
        else:
            assert sorted(lines) == list(range(x, x + 45 * 264))
            sizes = [528] * 22 + [264]
            origin, count = x, z
        offset = 0
        for size in sizes:
            # Consecutive requests stress ARG writes. A direct decoder
            # or matrix calendar may insert idle slots between requests.
            sequence = lines[offset:offset + size]
            word = "".join("R" if line < origin + count else str((line - origin - count) % 2)
                           for line in sequence)
            for phase in (0, 1):
                peak = max(peak, replay(word, phase))
            routed += word.count("R")
            total += size
            active += int("R" in word)
            streams += 1
            offset += size
        assert offset == len(lines)
    assert streams == 612 and routed == 45 * in_result + 9 * z
    return {"additional_slots": extra_slots, "epochs": streams, "routed_epochs": active,
            "source_in_result": in_result, "codes_in_result": z,
            "general_lines": x + 43 * 264 - z + 44 * 264 - z,
            "operand_requests": total, "routed_requests": routed,
            "staging_writes": routed, "staging_reads": routed, "peak_live": peak}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"projection": verify_frontier(), "synthetic": all_words(),
              "sana": [archived_streams(s) for s in (0, 4)],
              "late_can_stage": first_possible([0], 0, 2),
              "saturation_can_stage": first_possible([0, 1, 2], -4, 1),
              "relaxed_positive": first_possible([0, 1, 2], -4, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report)[:2300])
    assert not report["projection"]["mismatches"]
    assert report["projection"]["projection"] == 379
    assert report["projection"]["fixed_scratch"] is None
    assert not report["late_can_stage"] and not report["saturation_can_stage"]
    assert report["relaxed_positive"]


if __name__ == "__main__":
    main()
