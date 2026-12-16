"""Coallocate banked source reads and compact-observer metadata before overwrite."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
import gzip
from itertools import product
import json
from pathlib import Path
import sys

from bf16_common_lattice import grouped
from compact_observer_feeder import one_check, peak
from compact_variance_observer import observer, quantizer_step
from conv_bank_deadlines import requests
from conv_budgeted_issues import UNIT
from conv_circular_feeder import free_slots, source_windows
from conv_lattice_promotion import source_arrays
from conv_receiver_energy import dot, prepare


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/banked-compact-observer-20261216/protocol.json"
PATHS = ("im2col", "winograd")
AXES = ("source_pitches", "ring_depths", "layouts", "write_gaps", "ports", "preparation_gaps")


class Flow:
    def __init__(self):
        self.out = [[], []]
        self.target, self.capacity, self.original = [], [], []

    def node(self):
        self.out.append([])
        return len(self.out) - 1

    def add(self, source, target, capacity):
        index = len(self.capacity)
        self.out[source].append(index)
        self.out[target].append(index + 1)
        self.target.extend((target, source))
        self.capacity.extend((capacity, 0))
        self.original.extend((capacity, 0))
        return index

    def levels(self):
        levels = [-1] * len(self.out)
        levels[0] = 0
        pending = deque((0,))
        while pending:
            node = pending.popleft()
            for edge in self.out[node]:
                target = self.target[edge]
                if self.capacity[edge] and levels[target] < 0:
                    levels[target] = levels[node] + 1
                    pending.append(target)
        return levels

    def fill(self):
        total = 0
        while True:
            levels = self.levels()
            if levels[1] < 0:
                # The residual cut independently certifies optimal cardinality.
                value = sum(self.original[edge] for node, edges in enumerate(self.out)
                            if levels[node] >= 0 for edge in edges if levels[self.target[edge]] < 0)
                assert value == sum(self.capacity[edge ^ 1] for edge in self.out[0])
                return total
            cursor = [0] * len(self.out)

            def push(node, amount):
                if node == 1:
                    return amount
                edges = self.out[node]
                while cursor[node] < len(edges):
                    edge = edges[cursor[node]]
                    target = self.target[edge]
                    if self.capacity[edge] and levels[target] == levels[node] + 1:
                        added = push(target, min(amount, self.capacity[edge]))
                        if added:
                            self.capacity[edge] -= added
                            self.capacity[edge ^ 1] += added
                            return added
                    cursor[node] += 1
                return 0

            while added := push(0, len(self.out)):
                total += added


def schedule(raw, metadata, calendars, bus, fixed=None, retention=None):
    flow = Flow()
    occupied = set() if fixed is None else {(raw[word][0], tick) for word, tick in fixed.items()}
    occupied_counts = Counter(tick for _, tick in occupied)
    time_nodes, port_nodes = {}, {}

    def available(bank, first, exclusive):
        slots = calendars[bank]
        return slots[bisect_left(slots, first):bisect_left(slots, exclusive)]

    cache_gates = {}
    if retention is not None:
        assert not metadata and fixed is None
        budget, retire, other = retention
        cuts = {tick + 1 for bank, first, exclusive in raw.values()
                for tick in available(bank, first, exclusive)}
        if not cuts:
            return None
        cuts = sorted(cuts | other.keys())
        retirement = sorted(retire.values())
        cache_gates = {tick: flow.node() for tick in cuts}
        successors = [cache_gates[tick] for tick in cuts[1:]]
        extra = 0
        for tick, downstream in zip(cuts, [*successors, 1], strict=True):
            extra += other.get(tick, 0)
            if extra > budget:
                return None
            # The outgoing value counts source deliveries up to this cut.
            already_retired = bisect_left(retirement, tick + 1)
            flow.add(cache_gates[tick], downstream, budget - extra + already_retired)

    def jobs(table):
        edges = {}
        for key, (bank, first, exclusive) in table.items():
            node = flow.node()
            flow.add(0, node, 1)
            choices = []
            for tick in reversed(available(bank, first, exclusive)):
                if (bank, tick) in occupied or occupied_counts[tick] == bus:
                    continue
                if tick not in time_nodes:
                    time_nodes[tick] = flow.node()
                    flow.add(time_nodes[tick], cache_gates.get(tick + 1, 1), bus - occupied_counts[tick])
                port = (bank, tick)
                if port not in port_nodes:
                    port_nodes[port] = flow.node()
                    flow.add(port_nodes[port], time_nodes[tick], 1)
                choices.append((tick, flow.add(node, port_nodes[port], 1)))
            edges[key] = choices
        return edges

    raw_edges = jobs(raw) if fixed is None else {}
    if fixed is None and flow.fill() != len(raw):
        return None
    meta_edges = jobs(metadata)
    completed = flow.fill()

    def chosen(edges):
        return {key: tick for key, choices in edges.items()
                for tick, edge in choices if flow.capacity[edge ^ 1]}

    reads = chosen(raw_edges) if fixed is None else fixed
    decisions = chosen(meta_edges)
    assert len(reads) == len(raw) and len(decisions) == completed
    used = Counter()
    per_port = set()
    for r, definitions in ((reads, raw), (decisions, metadata)):
        for key, tick in r.items():
            bank, release, deadline = definitions[key]
            assert release <= tick < deadline and tick in calendars[bank]
            assert (bank, tick) not in per_port
            per_port.add((bank, tick))
            used[tick] += 1
    assert not used or max(used.values()) <= bus
    if retention is not None:
        alive = Counter(other)
        for word, tick in reads.items():
            alive[tick + 1] += 1
            alive[retire[word]] -= 1
        occupied = 0
        for tick in sorted(alive):
            occupied += alive[tick]
            assert 0 <= occupied <= budget
        assert occupied == 0
    return reads, decisions


def minimum_cache(raw, retire, calendars, bus, witness, force, extra_epochs=()):
    other = Counter()
    for start, end, size in extra_epochs:
        other[start] += size
        other[end] -= size
    lower = peak([*((t, retire[word], 1) for word, t in force.items()), *extra_epochs])
    initial = peak([*((t + 1, retire[word], 1) for word, t in witness.items()), *extra_epochs])
    if lower == initial:
        return initial, initial, lower, witness
    # Most source-flow witnesses are already cache-optimal. A cut
    # just below their observed peak certifies that in one solve.
    improved = schedule(raw, {}, calendars, bus, retention=(initial - 1, retire, other))
    if improved is None:
        return initial, initial, lower, witness
    reads, _ = improved
    left, right = lower, initial - 1
    while left < right:
        mid = (left + right) // 2
        candidate = schedule(raw, {}, calendars, bus, retention=(mid, retire, other))
        if candidate is None:
            left = mid + 1
        else:
            right = mid
            reads, _ = candidate
    return initial, left, lower, reads


def while_live(rules, setting, path):
    pitch, depth, layout, write_gap, port, gap = setting
    lanes = rules["reduction_words"]
    per_tile = 36 if path == "im2col" else 16
    generator = requests(6, lanes, lanes, path)
    use = [next(generator) for _ in range(2 * per_tile)]
    first, last = {}, {}
    for index, words in enumerate(use):
        for word in words:
            first.setdefault(word, index * gap)
            last[word] = index * gap
    windows = source_windows(first, pitch, lanes, depth, layout, write_gap, rules)
    calendars = free_slots(windows, layout, write_gap, port, rules)
    # After the source expires its bank remains useful for metadata.
    # Extend the same deterministic concurrent-write map.
    horizon = max(expiry for _, _, expiry in windows.values()) + 8 * len(use) + 32
    for bank, calendar in enumerate(calendars):
        final = max(expiry for _, _, expiry in windows.values())
        for tick in range(final, horizon):
            written = ((tick // write_gap) % 2 if layout == "alternating" else 0)
            if port == "separate" or tick % write_gap or bank // rules["words_per_packet"] != written:
                calendar.append(tick)
    def raw_jobs(start):
        return {word: (bank, release, min(expiry, start + first[word]))
                for word, (bank, release, expiry) in windows.items()}

    bus = rules["read_tokens_per_tick"]
    lo = max(release + 1 - first[word] for word, (_, release, _) in windows.items())
    hi = max(expiry for _, _, expiry in windows.values())
    if schedule(raw_jobs(hi), {}, calendars, bus) is None:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if schedule(raw_jobs(mid), {}, calendars, bus) is None:
            lo = mid + 1
        else:
            hi = mid
    assert schedule(raw_jobs(lo - 1), {}, calendars, bus) is None
    raw = raw_jobs(lo)
    reads, _ = schedule(raw, {}, calendars, bus)
    retire = {word: lo + d for word, d in last.items()}
    force = {word: expiry for word, (_, _, expiry) in windows.items() if expiry < retire[word]}
    raw_peak, raw_minimum, raw_expiry_floor, cache_reads = minimum_cache(
        raw, retire, calendars, bus, reads, force)
    preparation = 1 if path == "im2col" else 4
    ready = [lo + i * gap + preparation for i in range(len(use))]
    starts = []
    end = 0
    for when in ready:
        starts.append(max(when, end))
        end = starts[-1] + 2
    extra_epochs = [(when, start + 2, 512 // rules["word_bytes"]) for when, start in zip(ready, starts, strict=True)]
    wide_initial, wide_minimum, _, wide_reads = minimum_cache(
        raw, retire, calendars, bus, cache_reads, force, extra_epochs)
    return dict(raw=raw, last=retire, calendars=calendars, reads=reads, cache_reads=cache_reads,
                raw_peak=raw_peak, raw_minimum=raw_minimum, raw_expiry_floor=raw_expiry_floor,
                wide_reads=wide_reads, wide_initial=wide_initial, wide_minimum=wide_minimum,
                ready=ready, starts=starts, launch=lo, per_tile=per_tile)


def metadata_jobs(profile, rules, delay):
    path_slots = rules["metadata_slots"]
    jobs = {}
    for index, (ready, deadline) in enumerate(zip(profile["ready"], profile["starts"], strict=True)):
        release = profile["starts"][index - path_slots] if index >= path_slots else 0
        cutoff = deadline - delay
        if ready <= cutoff and release < cutoff:
            jobs[index] = (index % rules["banks"], release, cutoff)
    return jobs


def exact_format(value, precision, smallest):
    magnitude = abs(value)
    if not magnitude:
        return True
    low = (magnitude & -magnitude).bit_length() - 1
    high = magnitude.bit_length() - 1
    return low + UNIT >= smallest and high + UNIT <= 127 and high - low + 1 <= precision


def captures(spec):
    source = json.loads((ROOT / spec["source_protocol"]).read_bytes())
    numeric = json.loads((ROOT / spec["numeric_protocol"]).read_bytes())
    source["position_starts"] = [[0, 0], [0, 2]]
    source["patch_limit"] = 1
    numeric["residual_fraction_bits"] = [8]
    for archive in source["archives"]:
        pairs = [(key, [(a >> 16, b >> 16) for a, b in words])
                 for key, words in grouped(archive, source) if key[5] == 0]
        assert len(pairs) == 2
        left, right = (source_arrays(rows) for _, rows in pairs)
        assert all(a[4*y+2:4*y+4] == b[4*y:4*y+2]
                   for a, b in zip(left, right, strict=True) for y in range(4))
        for family in source["weight_families"]:
            case = {}
            formats = {}
            for path in PATHS:
                tiles = []
                format_stats = Counter()
                for _, rows in pairs:
                    matrices, x, e = prepare(rows, family, source["active_outputs"], 8, path)
                    reference = [sum(parts) for parts in zip(*([dot(w, z) for w in m]
                                 for m, z in zip(matrices, x, strict=True)), strict=True)]
                    packets = []
                    for weights, operand, error in zip(matrices, x, e, strict=True):
                        bf16 = [exact_format(v, 8, -133) for v in operand]
                        fp32 = [exact_format(v, 24, -149) for v in operand]
                        format_stats.update(lanes=len(operand), packets=1, bf16_lanes=sum(bf16),
                                            fp32_lanes=sum(fp32), bf16_packets=int(all(bf16)),
                                            fp32_packets=int(all(fp32)))
                        actual, options = observer(weights, operand, error, quantizer_step(operand, 8), numeric)
                        packets.append((actual, options["shift_square/8"]))
                    tiles.append((reference, packets))
                case[path] = tiles
                formats[path] = format_stats
            for (a, _), (b, _) in zip(case["im2col"], case["winograd"], strict=True):
                assert a == b
            yield (archive[0], family), case, formats


def replay(profile, reads, meta, tiles, rules, delay, path, active=True):
    chunks = [(tick + 1, profile["last"][word], rules["word_bytes"]) for word, tick in reads.items()]
    source_peak = peak(chunks)
    per_tile = profile["per_tile"]
    assert len(tiles) * (10240 if path == "winograd" else 2048) <= rules["result_budget"]
    matrix = returns = vector = observer_clock = 0
    prepared, meta_epochs = [], []
    used = 0
    last_outputs, issued = [], []
    for tile, (reference, packets) in enumerate(tiles):
        assert len(packets) == per_tile
        budget = max(max(map(abs, reference)), 1 << 151) // 64
        limits = [(0, 0)] * len(reference)
        error = [0] * len(reference)
        for index, (actual, next_box) in enumerate(packets):
            i = tile * per_tile + index
            ready, cutoff = profile["ready"][i], profile["starts"][i]
            would_start = max(ready, matrix)
            assert would_start <= cutoff
            narrow = False
            start = would_start
            if i in meta and active:
                publication = max(ready, meta[i] + 1, observer_clock) + delay
                meta_epochs.append((meta[i], cutoff, rules["metadata_bytes"]))
                if publication <= cutoff:
                    observer_clock = publication
                    start = max(start, publication)
                    proposed, narrow = one_check(limits, next_box, budget)
                    if narrow:
                        limits = proposed
                        error = [a + b for a, b in zip(error, actual, strict=True)]
                        used += 1
            assert max(map(abs, error)) <= budget
            matrix = start + (1 if narrow else 2)
            assert matrix <= cutoff + 2
            prepared.append((ready, matrix, 768 if active else 512))
            issued.append((start, matrix, narrow))
        returns = max(returns, matrix) + (32 if path == "winograd" else 8)
        vector = max(vector, returns) + (16 if path == "winograd" else 4)
        last_outputs.append(vector)
    assert peak(meta_epochs) <= rules["metadata_slots"] * rules["metadata_bytes"]
    reserve = rules["metadata_slots"] * rules["metadata_bytes"] if active else 0
    footprint = peak([*chunks, *prepared]) + reserve
    return dict(last=last_outputs[-1], first=last_outputs[0], narrow=used, source_peak=source_peak,
                prepared_peak=peak(prepared), footprint=footprint, issued=issued, retire=last_outputs)


def controls():
    cases = 0
    cal = [[0, 1, 2], [0, 1, 2]]
    raw = {0: (0, 0, 2), 1: (1, 0, 3)}
    for bus, bank, release, expiry in product((1, 2), range(2), range(3), range(1, 4)):
        meta = {2: (bank, release, expiry)}
        outcome = schedule(raw, meta, cal, bus)
        assert outcome is not None
        best = 0
        for a, b, c in product(range(2), range(3), range(release, expiry)):
            assigned = [(0, a), (1, b), (bank, c)]
            if len(set(assigned)) == 3 and max(Counter(t for _, t in assigned).values()) <= bus:
                best = 1
        assert len(outcome[1]) == best
        cases += 1
    # Later consumption can violate retention despite relaxing first-use
    # deadlines, when a future producer write fixes the last read time.
    raw = {0: (0, 1, 2), 1: (1, 1, 2)}
    assert schedule(raw, {}, cal, 2, retention=(0, {0: 2, 1: 2}, {})) is not None
    assert schedule(raw, {}, cal, 2, retention=(1, {0: 3, 1: 3}, {})) is None
    assert schedule(raw, {}, cal, 2, retention=(2, {0: 3, 1: 3}, {})) is not None
    # A competing footprint can grow at a time with no permitted read.
    assert schedule(raw, {}, cal, 2, retention=(2, {0: 4, 1: 4}, {3: 1, 4: -1})) is None
    assert schedule(raw, {}, cal, 2, retention=(3, {0: 4, 1: 4}, {3: 1, 4: -1})) is not None
    assert exact_format(0, 8, -133)
    assert exact_format(-255 << 140, 8, -133) and not exact_format(257 << 140, 8, -133)
    assert not exact_format(1, 8, -133) and exact_format(1, 24, -149)
    return cases


def run(spec):
    numeric = list(captures(spec))
    cases, witnesses, retention = [], {}, []
    for setting in product(*(spec[field] for field in AXES)):
        for path in PATHS:
            profile = while_live(spec, setting, path)
            if profile is None:
                cases.append(dict(setting=setting, path=path, infeasible=True))
                continue
            bus = spec["read_tokens_per_tick"]
            retention.append(dict(setting=setting, path=path, launch=profile["launch"],
                                  raw_peak=profile["raw_peak"], minimum=profile["raw_minimum"],
                                  expiry_only=profile["raw_expiry_floor"], wide_initial=profile["wide_initial"],
                                  wide_minimum=profile["wide_minimum"]))
            for delay in spec["observer_delays"]:
                jobs = metadata_jobs(profile, spec, delay)
                fixed = schedule(profile["raw"], jobs, profile["calendars"], bus, profile["reads"])
                cache_fixed = schedule(profile["raw"], jobs, profile["calendars"], bus, profile["cache_reads"])
                joint = schedule(profile["raw"], jobs, profile["calendars"], bus)
                assert max(len(fixed[1]), len(cache_fixed[1])) <= len(joint[1])
                for label, paths, _ in numeric:
                    wide = replay(profile, profile["wide_reads"], {}, paths[path], spec, delay, path, active=False)
                    assert wide["footprint"] == spec["word_bytes"] * profile["wide_minimum"]
                    result = {}
                    for name, assigned in (("fixed", fixed), ("cache_fixed", cache_fixed), ("coallocated", joint)):
                        reads, meta = assigned
                        it = replay(profile, reads, meta, paths[path], spec, delay, path)
                        assert all(a <= b for a, b in zip(it["retire"], wide["retire"], strict=True))
                        result[name] = {k: v for k, v in it.items() if k not in ("issued", "retire")}
                        result[name]["metadata"] = len(meta)
                        gain = wide["last"] - it["last"]
                        key = f"{path}/{name}"
                        if key not in witnesses or gain > witnesses[key]["gain"]:
                            witnesses[key] = dict(setting=setting, label=label, gain=gain, wide=wide,
                                                  compact=it, reads=list(reads.items()), metadata=meta)
                    budgets = {}
                    for limit in spec["cache_budgets"]:
                        candidates = {name: it["last"] for name, it in result.items() if it["footprint"] <= limit}
                        if wide["footprint"] <= limit:
                            candidates["wide"] = wide["last"]
                        budgets[limit] = candidates
                    cases.append(dict(setting=setting, path=path, label=label, delay=delay,
                                      launch=profile["launch"], jobs=len(jobs), wide={k: v for k, v in wide.items()
                                          if k not in ("issued", "retire")}, variants=result, budgets=budgets))
    return dict(cases=cases, witnesses=witnesses, controls=controls(), retention=retention,
                formats=[dict(label=label, paths=stats) for label, _, stats in numeric])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    sys.setrecursionlimit(10000)
    result = run(spec)
    output.mkdir(parents=True, exist_ok=False)
    data = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    (output / "cases.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(json.dumps(dict(cases=len(result["cases"]), controls=result["controls"])), flush=True)


if __name__ == "__main__":
    main()
