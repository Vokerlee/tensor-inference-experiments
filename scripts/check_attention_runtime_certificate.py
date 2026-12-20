"""Price metadata acquisition and shared streaming moments after fallback-first P/V."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_attention_fallback_prefetch_transfer import compatible_finish, fixed_prefix, prefix_state
from compare_attention_joint_decision import SCAN, arrival
from compare_attention_late_reader import INGRESS, PROFILES
from compare_attention_protected_path import ROOT, TIMING, archive
from compare_attention_static_guards import audited_paths, eligibility
from verify_attention_scale_envelope import bounded24, ceil_div, envelope, load_head


PRIOR = ROOT / "reports/statistics/2026-12-20-attention-fallback-prefetch-transfer/split.json"
TESTS = (((512, 5, 0), (1, 3)), ((512, 11, 0), (0, 1)), ((512, 11, 4), (0, 2)))
READY = 161
GATE = 130
MODES = ("unfused", "shared")


def physical_menu(case, saved, profile):
    _, lead, cap, source = profile
    paths = audited_paths(case)
    resident = tuple(saved["initial"]) if saved["initial"] is not None else None
    # The protected prefix was generated from exactly this incumbent.
    raw_actions = saved["prefix"]
    actions = [(mode, *(tuple(x) if isinstance(x, list) else x for x in args)) for mode, *args in raw_actions]
    incumbent = dict(ids=saved["static_ids"], panel=resident, outcome=(saved["shared"], cap, actions))
    _, initial, prefix, _ = fixed_prefix(incumbent, paths, 4, cap, lead, source, GATE)
    assert tuple(actions) == prefix
    consumed = tuple(tuple(a[2] for a in prefix if a[0] == "P" and a[1] == row) for row in range(2))
    candidates = [[i for i, recipe in enumerate(paths) if recipe[:len(seen)] == seen] for seen in consumed]
    options = []
    for ids in product(*candidates):
        family = tuple(paths[i] for i in ids)
        state = prefix_state(family, initial, prefix, 4, cap, source)
        if state is None:
            continue
        remaining = [path[len(seen):] for path, seen in zip(family, consumed, strict=True)]
        unique = set().union(*remaining) - {state.resident}
        floor = max(state.prepared, READY) + len(unique) * TIMING["panel_ticks"]
        floor += sum(map(len, remaining)) * TIMING["lhs_ticks"]
        floor += (2 - state.retired) * TIMING["return_ticks"] + source.exact_read_ticks(family[0][-1][1])
        if floor >= saved["shared"]:
            continue
        tested = compatible_finish(family, initial, prefix, 4, cap, source, READY)
        if tested is None or tested[0] >= saved["shared"]:
            continue
        options.append(dict(ids=ids, finish=tested[0], peak=tested[1],
                            packets=[tuple(packet for packet in path if packet[2] == "direct") for path in family]))
    return sorted(options, key=lambda row: (row["finish"], row["peak"], row["ids"]))


def numerical(case, menu):
    p, raw_p, raw_v, information, ep, _ = load_head(tuple(case["head"]))
    _, _, stats = information
    maximum = max(abs(x) for row in raw_v for x in row)
    word, square = (1 << max(0, -ep - 24), 1 << max(0, -2 * ep - 44))
    public = 1 << max(0, -ep)
    descriptors = {}
    result = []
    existing = eligibility(case, audited_paths(case), 128)
    for option in menu:
        tests = []
        for row, (qi, packets) in enumerate(zip(case["pair"], option["packets"], strict=True)):
            prepared = []
            for packet in packets:
                key = row, packet
                if key not in descriptors:
                    start, stop, _ = packet
                    values = p[qi][start:stop]
                    result_packet = envelope(values, public, (word, square))
                    if result_packet["refuse"]:
                        descriptors[key] = None
                    else:
                        descriptors[key] = (result_packet["rounded"], result_packet["peak_rounded"], stats[packet], len(values))
                prepared.append(descriptors[key])
            tests.append(None if None in prepared else bounded24(p[qi], prepared, ep, maximum))
        certified = all(test is not None and test["accepts"] for test in tests)
        certified_archived = all(index in legal for index, legal in zip(option["ids"], existing, strict=True))
        assert all(t is None or t["limit"] <= sum(raw_p[qi]) * maximum // 128
                   for qi, t in zip(case["pair"], tests, strict=True))
        result.append(dict(**option, causal_certified=certified, archived_certified=certified_archived,
                           bounds=[None if t is None else {k: t[k] for k in ("overflow", "bound", "limit")} for t in tests]))
    needed = {packet for row in menu for path in row["packets"] for packet in path}
    return result, dict(value_width=len(raw_v[0]), value_rows=len(raw_v),
                        value_spans=sorted(needed), value_bytes=2 * len(raw_v) * len(raw_v[0]))


def moment_price(menu, keys, mode):
    """One counter update per covering (row, packet), independent of recipe count."""
    windows = Counter((row, packet) for entry in menu for row, packets in enumerate(entry["packets"])
                      for packet in packets)
    if mode == "shared":
        windows = Counter({key: 1 for key in windows})
    service = 0
    closing = {}
    updates = 0
    for pos in range(keys):
        for row in (0, 1):
            active = [key for key, count in windows.items() if key[0] == row and key[1][0] <= pos < key[1][1]
                      for _ in range(count)]
            # Include the once-per-row conservative mass update even
            # where no candidate uses a direct span.
            width = max(1, len(active))
            service = max(service, SCAN * arrival(pos, row, INGRESS)) + width
            updates += width
            for key in active:
                if pos + 1 == key[1][1]:
                    closing[key] = ceil_div(service, SCAN)
    return updates, closing, ceil_div(service, SCAN), windows


def price(menu, keys, source_space, mode):
    updates, closing, end, windows = moment_price(menu, keys, mode)
    snapshots = 0
    for t in range(1, end + 1):
        # Nine bytes of outward moment counters per open (row, span),
        # two shared three-byte mass counters, and three bytes for an
        # already prepared contribution per closed span. Price a three-
        # tick compact finalizer with unlimited independent slots.
        active, done = 0, 0
        for key, count in windows.items():
            row, (start, _, _) = key
            if arrival(start, row, INGRESS) <= t <= closing[key] + 2:
                active += count
            elif t > closing[key] + 2:
                done += count
        snapshots = max(snapshots, 6 + 9 * active + 3 * done)
    finishing = max((value + 3 for value in closing.values()), default=0)
    return dict(updates=updates, spans=sum(windows.values()), scan_end=end, earliest_choice=max(end, finishing) + 1,
                moment_bytes=snapshots, remaining_source_bytes=source_space, fits_source=snapshots <= source_space)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = PRIOR.read_bytes()
    earlier = json.loads(payload)
    records = archive("attention-common-path-guard")["cases"]
    layout = next(row for row in PROFILES if row[0] == "late_exact_split_fast")
    _, lead, cap, source = layout
    result = []
    for head, pair in TESTS:
        case = max((r for r in records if tuple(r["head"]) == head and tuple(r["pair"]) == pair and r["ticks"] == 4),
                   key=lambda r: r["k"])
        saved = next(r for r in earlier["held"] if tuple(r["head"]) == head)
        menu = physical_menu(case, saved, layout)
        verified, v = numerical(case, menu) if menu else ([], None)
        keys = audited_paths(case)[0][-1][1]
        retained = 4 * (keys - source.tail_lanes)
        service = {mode: price(menu, keys, cap - retained, mode) for mode in MODES} if menu else {}
        if menu:
            # The timed prefix has only these two value addresses available
            # by the gate. Deriving descriptor moments just from those reads
            # is possible only for intervals wholly covered by them.
            prefetched = [saved["initial"], *(act[1] for act in saved["prefix"] if act[0] == "F")]
            seen = set().union(*(set(range(packet[0], packet[1])) for packet in prefetched if packet))
            v["resident_rows_seen"] = len(seen)
            v["missing_descriptor_rows"] = len(set().union(*(set(range(packet[0], packet[1]))
                                                               for packet in v["value_spans"])) - seen)
            v["whole_head_reload_ticks_at_port"] = (ceil_div(v["value_bytes"], 256))
        result.append(dict(head=head, pair=pair, deadline=saved["shared"], fixed_gate=READY, candidates=verified,
                           service=service, v=v))
    args.output.write_text(json.dumps(dict(predecessor_sha256=sha256(payload).hexdigest(), results=result),
                                      separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
