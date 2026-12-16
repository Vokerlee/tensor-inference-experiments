"""Share source statistics across activation packet uses with priced lifetimes."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from banked_compact_observer import while_live
from compact_observer_feeder import peak
from conv_bank_deadlines import requests
from conv_budgeted_issues import BT, UNIT, blocks, minimum_header, round_group, weights
from observer_staging_cost import weight_values
from conv_finite_format import PRODUCT_UNIT
from ordered_buffer_flow import Window, raw_lifetimes
from receiver_certificate_frontier import Interval, envelope, moments, physical, prefix_certificate, tile_certificate
from service_duration_frontier import exact, internal_deadlines, output_ready, witness_inputs
from spatial_readout_frontier import WIDE, outputs_at_cuts, tile_values


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/source-reuse-observer-20261217/protocol.json"
WORD = 64


def read_archive(path):
    with ZipFile(ROOT / path) as archive:
        return json.loads(gzip.decompress(archive.read("cases.json.gz")))


def packet_words(profile, bank, path):
    width = bank["reduction_words"]
    rows = requests(6, width, width, path)
    result = [next(rows) for _ in profile["ready"]]
    return [tuple(row) for row in result]


def signed_views(path, rows):
    if path == "im2col":
        return [(tuple((word, 1) for word in row), 1) for row in rows]
    views = []
    for tile in range(2):
        for coord_y, coord_x in product(range(4), repeat=2):
            terms = []
            for word in rows[tile * 16 + coord_y * 4 + coord_x]:
                y, x, _ = word
                coefficient = BT[coord_y][y] * BT[coord_x][x - 2 * tile]
                assert coefficient in (-1, 1)
                terms.append((word, coefficient))
            signed = tuple(terms)
            reflected = tuple((word, -coeff) for word, coeff in terms)
            views.append((min(signed, reflected), 1 if signed < reflected else -1))
    return views


def verify_views(views, path, capture, outputs, per_tile):
    filters = weights(256, outputs, "positive")
    seen = {}
    for tile, source in enumerate(capture):
        for i, (row, _, _) in enumerate(blocks(source, filters, outputs, path)):
            signature, sign = views[tile * per_tile + i]
            canonical = tuple(sign * value for value in row)
            if signature in seen:
                assert canonical == seen[signature]
            seen[signature] = canonical
    assert len(seen) == len({signature for signature, _ in views})


def use_groups(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        assert len({word[:2] for word in row}) == 1
        groups[row].append(i)
    return dict(groups)


def gather_events(profile, rows, births, latency, limit=None):
    """Expand ordinary cache gathers into fixed 64-byte read cycles."""
    occupied = Counter()
    sources = defaultdict(list)
    for row, born in zip(rows, births, strict=True):
        begin = born - latency
        for i, word in enumerate(row):
            slot = begin + i // 8
            if limit is not None and slot >= limit:
                continue
            bank = profile["raw"][word][0]
            occupied[bank, slot] += 1
            sources[word].append(slot)
    return occupied, sources


def cached_words(plan, raw, banks, reserved, channels, target, reuse):
    """Give each missed word its latest free read; compute an exact demand witness."""
    read = {}
    jobs = defaultdict(list)
    theoretical = {}
    # Reuse is free only when the protected regular consumer reads by target.
    for index, word in enumerate(plan):
        existing = reuse.get(word, ())
        if existing and min(existing) < target:
            read[index] = (min(existing), False)
        else:
            jobs[banks[word]].append((raw[word], index))
    failures = []
    for bank, items in jobs.items():
        required = Counter(born for born, _ in items)
        suffix_demand = 0
        for born in sorted(required, reverse=True):
            suffix_demand += required[born]
            suffix_slots = sum(channels - reserved[bank, tick] for tick in range(born, target))
            if suffix_demand > suffix_slots:
                failures.append((suffix_demand - suffix_slots, bank, born, target, suffix_demand, suffix_slots))
        theoretical[bank] = len(items)
        # Earliest-release slots go to the jobs that can use them; reversing
        # time packages the observations as late as the same feasibility allows.
        limit = target - 1
        left = channels - reserved[bank, limit]
        for born, index in sorted(items, reverse=True):
            while left == 0:
                limit -= 1
                left = channels - reserved[bank, limit]
            if limit < born:
                break
            read[index] = (limit, True)
            left -= 1
    assert bool(failures) == (len(read) != len(plan))
    return read, max(failures, default=None), sum(theoretical.values())


def independent_controls():
    # Exhaustive comparator for the demand test and latest constructive reclaim.
    checks = 0
    words = tuple(range(3))
    banks = dict.fromkeys(words, 0)
    for arrivals, slots, capacity in product(product(range(3), repeat=3), product(range(2), repeat=3), (1, 2)):
        raw = dict(zip(words, arrivals, strict=True))
        reserved = Counter({(0, i): r for i, r in enumerate(slots)})
        read, cut, _ = cached_words(words, raw, banks, reserved, capacity, 3, {})
        possible = any(
            all(slot >= raw[word] for word, slot in enumerate(assignment))
            and all(assignment.count(slot) + booked <= capacity for slot, booked in enumerate(slots))
            for assignment in product(range(3), repeat=len(words))
        )
        assert (cut is None and len(read) == len(words)) == possible
        checks += 1
    return checks


def per_source_timing(grouped, arrivals, update_rate, finalize):
    # First form one exact summary per available vector on one engine.
    reductions = {}
    now = 0
    for ready, source in sorted((max(arrivals[word] for word in source), source) for source in grouped):
        now = max(ready, now) + 1
        reductions[source] = now
    all_updates = {}
    tick = used = 0
    for source, when in reductions.items():
        finishes = []
        for _ in grouped[source]:
            if tick < when:
                tick, used = when, 0
            finishes.append(tick + 1)
            used += 1
            if used == update_rate:
                tick += 1
                used = 0
        all_updates[source] = max(finishes)
    return reductions, all_updates, max(all_updates.values()) + finalize


def observer_intervals(groups, arrivals, reductions, updates, moment_bytes, state_bytes, decision):
    scratch = [(arrivals[word], reductions[source], WORD) for source in groups for word in source]
    retained = [(resolved, updates[source], moment_bytes) for source, resolved in reductions.items()]
    state = [(min(reductions.values()), decision, state_bytes)]
    return scratch + retained + state


def scratch_traffic(groups, arrivals, reductions, updates, moment_bytes):
    # Directly arriving words may bypass scratch in the reduction cycle.
    stored = sum(arrivals[word] < reductions[source] - 1 for source in groups for word in source)
    return dict(fragment_store_bytes=stored * WORD, fragment_load_bytes=stored * WORD,
                descriptor_store_bytes=len(reductions) * moment_bytes,
                descriptor_load_bytes=len(updates) * moment_bytes)


def ceil_div(value, unit):
    return -(-value // unit)


def scaled_moments(row, quantized):
    x = moments(row)
    error = moments(quantized)
    data = x + error
    nonzero = [abs(x) for x in data if x]
    shift = min(((value & -value).bit_length() - 1 for value in nonzero), default=0)
    return data, max((abs(value) >> shift).bit_length() + 1 for value in data)


def round_with_step(value, step):
    quotient, fraction = divmod(abs(value), step)
    up = 2 * fraction > step or (2 * fraction == step and quotient % 2 == 1)
    reconstructed = min(127, quotient + up) * step
    return reconstructed - value if value >= 0 else -reconstructed - value


def scale_bank(row, source, arrivals, sizes):
    """Check a speculative bank of dyadic scales chosen by the first fragment."""
    first_tick = min(arrivals[word] for word in source)
    first = [value for i, word in enumerate(source) if arrivals[word] == first_tick
             for value in row[32 * i:32 * (i + 1)]]
    maximum = max(map(abs, first))
    full = max(map(abs, row))
    if full == 0:
        return dict(offset=0, bank={str(k): True for k in sizes}, first_bytes=64 * (len(first) // 32))
    if maximum == 0:
        return dict(offset=None, bank={str(k): False for k in sizes}, first_bytes=64 * (len(first) // 32))
    base = minimum_header(maximum, UNIT, 127)
    actual, original = round_group(row, 8)
    offset = actual - base
    assert offset >= 0
    checks = {}
    for width in sizes:
        if offset < width:
            # Accumulate signed and absolute residuals separately for each
            # scenario. Only the matching final scale is ever consulted.
            tables = [moments([round_with_step(value, 1 << (base + index - UNIT)) for value in row])
                      for index in range(width)]
            assert tables[offset] == moments(original)
        checks[str(width)] = offset < width
    return dict(offset=offset, bank=checks, first_bytes=64 * (len(first) // 32))


def memo_source_rows(tiles, packet_table, src, filters, outputs, bank_widths):
    sources = {}
    size = len(packet_table) // len(tiles)
    for i, tile in enumerate(tiles):
        for j, (row, _, _) in enumerate(blocks(tile, filters, outputs, "im2col")):
            key = packet_table[i * size + j]
            if key not in sources:
                _, residual = round_group(row, 8)
                sources[key] = scaled_moments(row, residual), scale_bank(row, key, src, bank_widths)
    return sources



def fixed_observer(path, tile, rows, cached, mask, filters, outputs, exponent, precision):
    """Outward-round moments' envelopes into bounded-width accumulators."""
    assert path == "im2col"
    unit = 1 << (exponent - PRODUCT_UNIT)
    limit = (1 << (precision - 1)) - 1
    state = [[0] * 5 for _ in range(4 * outputs)]
    max_record = 0
    for i, ((_, kernel, _), narrow) in enumerate(zip(blocks(tile, filters, outputs, path), mask, strict=True)):
        # One shared source record holds both the source and INT8 residual moments.
        data, bits = cached[rows[i]][0]
        max_record = max(max_record, bits)
        exact, residual = data[:2], data[2:] if narrow else (0, 0)
        for out, w in enumerate(kernel):
            source = envelope(exact, min(w), max(w))
            error = envelope(residual, min(w), max(w))
            magnitude = max(map(abs, w)) * (exact[1] + residual[1])
            changes = [source.lo // unit, ceil_div(source.hi, unit), error.lo // unit,
                       ceil_div(error.hi, unit), ceil_div(magnitude, unit)]
            index = out * 4 + i // 9
            state[index] = [a + b for a, b in zip(state[index], changes, strict=True)]
            if any(abs(value) > limit for value in (*changes, *state[index])):
                return None, max_record
    result = []
    for lo, hi, minus, plus, magnitude in state:
        # At most 18 FP32 additions. The accumulated roundoff is bounded
        # by 36 * (2^-24 * absolute contribution mass + 2^-150).
        radius = ceil_div(36 * magnitude, 1 << 24) + 1
        if max(abs(minus - radius), abs(plus + radius)) > limit:
            return None, max_record
        result.append((Interval(lo * unit, hi * unit), Interval((minus - radius) * unit, (plus + radius) * unit)))
    return tuple(result), max_record



def common_schedule(path, profile, case, bank, cfg, phase, charge, decision):
    """Keep actual preparation and issue history common before a causal choice."""
    n = len(phase["births"])
    per_tile = profile["per_tile"]
    latency = 1 if path == "im2col" else 4
    selected = [use and i >= per_tile and born - latency >= decision
                for i, ((_, _, use), born) in enumerate(zip(case["compact"]["issued"], phase["births"], strict=True))]
    if not any(selected):
        return None
    d = phase["finish"]
    args, earliest, _, _ = physical(case, profile, selected, bank, cfg, (WIDE, "int8"), charge, 256,
                                    path, "prefix_tap", d, decision)
    if earliest > d:
        return None
    windows, durations, sizes, raw, users, _, period, origin, r, v, per_tile, reserve = args
    fixed = [Window(when, when) if when - latency < decision else Window(max(decision + latency, span.first), span.last)
             for when, span in zip(phase["births"], windows, strict=True)]
    limits = internal_deadlines(d, len(durations) // per_tile, r, v)
    limits[0] = min(limits[0], phase["matrix_ends"][0])
    result, _ = exact(fixed, durations, sizes, raw, users, latency, period, origin, limits, per_tile, reserve)
    if result is None:
        return None
    for key, boundary in (("births", decision + latency), ("begins", decision)):
        assert [x for x in result[key] if x < boundary] == [x for x in phase[key] if x < boundary]
    result.update(finish=output_ready(result["matrix_ends"], r, v), durations=durations, payloads=sizes,
                  bytes_sent=sum(sizes), selected=[i for i in range(n) if selected[i]], reserve=reserve)
    return result


def memory(profile, rows, word_born, branch, read_plan, observer, decision, reserve, ports, aggregate):
    ordinary, first = gather_events(profile, rows, branch["births"], 1)
    alive_until = {word: max(times) + 1 for word, times in first.items()}
    for word, tick in read_plan.items():
        bank = profile["raw"][word][0]
        ordinary[bank, tick] += 1
        alive_until[word] = max(alive_until[word], tick + 1)
    demand = Counter()
    for (_, tick), count in ordinary.items():
        demand[tick] += count
    raw = [(born, alive_until[word], WORD) for word, born in word_born.items()]
    staged = [(born, start + ticks, size) for born, start, ticks, size in
              zip(branch["births"], branch["begins"], branch["durations"], branch["payloads"], strict=True)]
    max_bank, max_global = max(ordinary.values()), max(demand.values())
    assert all(tick < decision for tick in read_plan.values())
    return dict(raw_prepared=peak(raw + staged) + reserve, total=peak(raw + staged + observer) + reserve,
                observer=peak(observer), per_bank=max_bank, aggregate=max_global,
                port_legal=max_bank <= ports and max_global <= aggregate)


def try_cache_plans(profile, rows, raw, original, ports, anchor, update_rates, finalize):
    baseline, first = gather_events(profile, rows, original["births"], 1)
    banks = {word: profile["raw"][word][0] for word in raw}
    sources = use_groups(rows)
    unique = tuple(raw)
    edges = [word for packet in rows for word in packet]
    findings, plans = {}, {}
    candidates = range(max(raw.values()), anchor + 1)
    for port in ports:
        for name, trial, reuse in (("occurrences", edges, {}), ("distinct", unique, {}), ("piggyback", unique, first)):
            summary = None
            try_earliest = []
            for target in candidates:
                assignment, cut, count = cached_words(trial, raw, banks, baseline, port, target, reuse)
                if target == anchor:
                    summary = dict(required_reads=count, obstruction=cut, feasible=cut is None)
                if cut is not None:
                    continue
                try_earliest.append(target)
                if name == "occurrences":
                    continue
                arrivals = {word: assignment[i][0] + 1 for i, word in enumerate(trial)}
                paid = {word: assignment[i][0] for i, word in enumerate(trial) if assignment[i][1]}
                for rate in update_rates:
                    reductions, fanout, finish = per_source_timing(sources, arrivals, rate, finalize)
                    key = f"{name}/{port}/{rate}"
                    score = (max(finish, anchor), len(paid), target)
                    if key not in plans or score < plans[key][0]:
                        plans[key] = (score, arrivals, paid, reductions, fanout)
            findings[f"{name}/{port}"] = dict(earliest=min(try_earliest, default=None), at_anchor=summary)
    return findings, plans


def replay(spec):
    staging = json.loads((ROOT / spec["staging_protocol"]).read_text())
    previous = read_archive(spec["staging_evidence"])
    assert previous["protocol_sha256"] == sha256((ROOT / spec["staging_protocol"]).read_bytes()).hexdigest()
    observer = json.loads((ROOT / staging["receiver_protocol"]).read_text())
    branch = json.loads((ROOT / observer["previous_protocol"]).read_text())
    reference = read_archive(observer["previous_evidence"])
    bank = json.loads((ROOT / branch["banked_protocol"]).read_text())
    upstream = json.loads((ROOT / branch["upstream_protocol"]).read_text())
    captures, paired = {}, {}
    for name, key, case, mask, tiles, outputs, _ in witness_inputs(upstream, bank):
        captures[case["label"][0]] = (tiles, outputs)
        if name.endswith("/coallocated"):
            paired[key[0]] = key[1], case
    traced, audit, timing = {}, {}, {}
    for path, (setting, case) in paired.items():
        profile = while_live(bank, setting, path)
        assert profile is not None
        rows = packet_words(profile, bank, path)
        views = signed_views(path, rows)
        for tiles, outputs in captures.values():
            verify_views(views, path, tiles, outputs, profile["per_tile"])
        traced[path] = dict(packets=len(rows), source_words=len({w for row in rows for w in row}),
                            raw_references=sum(map(len, rows)), distinct_supports=len({tuple(row) for row in rows}),
                            signed_views=len({signature for signature, _ in views}))
        if path != "im2col":
            continue
        groups = use_groups(rows)
        raw, _, _ = raw_lifetimes(dict(profile, cache_reads={tuple(w): t for w, t in case["reads"]}), path, bank)
        assert set(raw) == {word for row in rows for word in row}
        phase = reference["calendar"][path]["0"]["wide+wide"]
        per_tile = profile["per_tile"]
        anchor = phase["matrix_ends"][0] + 12
        timing = {}
        audit, candidates = try_cache_plans(profile, rows, raw, phase, spec["bank_ports"], anchor,
                                           spec["update_ports"], spec["finalize_ticks"])
        for rate in spec["update_ports"]:
            reductions, updated, finished = per_source_timing(groups, raw, rate, spec["finalize_ticks"])
            candidates[f"ingress/1/{rate}"] = ((max(finished, anchor), 0, None), raw, {}, reductions, updated)
        available = set()
        for placement, (score, arrivals, charged, reductions, fanout) in candidates.items():
            decision, reads, target = score
            available.update(reductions)
            assert reads == len(charged) and all(t < decision for t in charged.values())
            ports = int(placement.split("/")[1])
            for charge in branch["descriptor_ticks"]:
                attempt = common_schedule(path, profile, case, bank, staging, phase, charge, decision)
                if not attempt:
                    timing[f"{placement}/{charge}"] = dict(decision=decision, preview_reads=reads, target=target,
                                                            variants=[], selected=[], finish=None)
                    continue
                fallback = dict(phase, durations=[2] * len(rows), payloads=[512] * len(rows))
                variants = []
                for summary, state, aggregate in product(spec["moment_bytes"], spec["certificate_state_bytes"],
                                                         spec["aggregate_read_limits"]):
                    live = observer_intervals(groups, arrivals, reductions, fanout, summary, state, decision)
                    wide = memory(profile, rows, raw, fallback, charged, live, decision, attempt["reserve"], ports, aggregate)
                    compact = memory(profile, rows, raw, attempt, charged, live, decision, attempt["reserve"], ports, aggregate)
                    variants.append(dict(summary=summary, state=state, aggregate=aggregate,
                                         wide=wide, compact=compact,
                                         scratch_io=scratch_traffic(groups, arrivals, reductions, fanout, summary),
                                         legal=wide["port_legal"] and compact["port_legal"]))
                timing[f"{placement}/{charge}"] = dict(decision=decision, preview_reads=reads, target=target,
                                                       variants=variants, selected=attempt["selected"],
                                                       finish=attempt["finish"], bytes=attempt["bytes_sent"])
        assert len(available) == len(groups)
        numerical = []
        for (capture, (tiles, outputs)), family in product(captures.items(), [*branch["families"], *staging["extra_weights"]]):
            filters = weight_values(256, outputs, family)
            empty = [False] * per_tile
            first_ref, first_candidate = tile_values(path, tiles[0], empty, filters, outputs, [WIDE])
            second_ref, _ = tile_values(path, tiles[1], empty, filters, outputs, [WIDE])
            reference_values = (first_ref, second_ref)
            bias = max(abs(value) for site in reference_values for value in site) // 2
            left = tile_certificate(path, tiles[0], empty, filters, outputs, WIDE, 256)
            cached = {}
            sources = memo_source_rows(tiles, rows, raw, filters, outputs, spec["scale_bank_widths"])
            rows_for_case = {}
            for key, row in timing.items():
                selected = tuple(row["selected"])
                if not selected:
                    continue
                if selected not in cached:
                    mask = [i in selected for i in range(per_tile, len(rows))]
                    right = tile_certificate(path, tiles[1], mask, filters, outputs, "int8", 256)
                    _, compact = tile_values(path, tiles[1], mask, filters, outputs, ["int8"])
                    truth = outputs_at_cuts(reference_values, (first_candidate[WIDE], compact["int8"]), bias)
                    proof = {readout: prefix_certificate(left, first_candidate[WIDE], right, bias, readout)
                             for readout in observer["readouts"]}
                    for readout in proof:
                        assert truth[readout]["error"] <= proof[readout]["bound"]
                        assert truth[readout]["amplitude"] >= proof[readout]["amplitude"]
                    coarse = {}
                    for exponent in spec["certificate_grid_exponents"]:
                        x, bits_a = fixed_observer(path, tiles[0], rows[:per_tile], sources,
                                                   empty, filters, outputs, exponent, 32)
                        y, bits_b = fixed_observer(path, tiles[1], rows[per_tile:], sources,
                                                   mask, filters, outputs, exponent, 32)
                        row = dict(max_moment_bits=max(bits_a, bits_b), state_bytes=2 * 4 * outputs * 5 * 4)
                        if x is not None and y is not None:
                            row["proof"] = {cut: prefix_certificate(x, first_candidate[WIDE], y, bias, cut)
                                            for cut in observer["readouts"]}
                            for cut, bound in row["proof"].items():
                                assert truth[cut]["error"] <= bound["bound"]
                                assert bound["amplitude"] <= truth[cut]["amplitude"]
                        coarse[str(exponent)] = row
                    scenarios = {str(width): all(sources[rows[i]][1]["bank"][str(width)] for i in selected)
                                 for width in spec["scale_bank_widths"]}
                    cached[selected] = dict(proof=proof, truth=truth, coarse=coarse, scale_bank=scenarios)
                rows_for_case[key] = cached[selected]
            numerical.append(dict(capture=capture, family=family, cases=rows_for_case,
                                  observation_scales=[row[1] for row in sources.values()]))
    print("verified source views", traced, flush=True)
    return dict(views=traced, bank_audit=audit, timing=timing, numerical=numerical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    checks = independent_controls()
    print("independent bank feasibility controls", checks, flush=True)
    data = dict(protocol_sha256=sha256(protocol).hexdigest(), checks=checks, **replay(json.loads(protocol)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
