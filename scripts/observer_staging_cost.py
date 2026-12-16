"""Price a read-only observer and speculative activation buffer on captured tiles."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from banked_compact_observer import while_live
from compact_observer_feeder import peak
from conv_bank_deadlines import requests
from conv_budgeted_issues import AT, weights
from ordered_buffer_flow import Window, raw_lifetimes
from receiver_certificate_frontier import Interval, physical, prefix_certificate, suffix, tile_certificate
from service_duration_frontier import exact, internal_deadlines, issue_immediately, output_ready, witness_inputs
from spatial_readout_frontier import WIDE, outputs_at_cuts, tile_values


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/observer-staging-cost-20261217/protocol.json"
WIDE_BYTES = 512
COMPACT_BYTES = 256


def occupied_reads(issue_starts, durations):
    return Counter(tick for start, duration in zip(issue_starts, durations, strict=True)
                   for tick in range(start, start + duration))


def greedy_beats(releases, demand, capacity, reserved):
    """Earliest completion in packet order under the fixed residual capacity."""
    now = used = 0
    completions = []
    for release in releases:
        if now < release:
            now, used = release, 0
        left = demand
        while left:
            spare = capacity - reserved[now] - used
            assert spare >= 0
            transfer = min(spare, left)
            used += transfer
            left -= transfer
            if capacity == reserved[now] + used:
                now += 1
                used = 0
        completions.append(now if used == 0 else now + 1)
    return completions


def independent_controls():
    # Compare greedy service with every feasible skip/serve sequence in a small grid.
    checks = 0
    for release in product(range(3), repeat=2):
        if release[0] > release[1]:
            continue
        for protected in product(range(2), repeat=4):
            reserved = Counter({time: count for time, count in enumerate(protected)})
            greedy = greedy_beats(release, 2, 1, reserved)[-1]
            optimum = None
            for slots in product((False, True), repeat=8):
                progress = 0
                for tick, issue in enumerate(slots):
                    if issue and not reserved[tick] and progress < 4 and tick >= release[progress // 2]:
                        progress += 1
                        if progress == 4:
                            optimum = tick + 1 if optimum is None else min(optimum, tick + 1)
                            break
            assert optimum == greedy
            checks += 1
    return checks


def observed(ready, starts, mode, read_capacity):
    if mode == "inline":
        return [tick + 1 for tick in ready], list(ready)
    fixed = occupied_reads(starts, [2] * len(starts)) if mode == "shared" else Counter()
    read_completions = greedy_beats(ready, 2, read_capacity, fixed)
    # A pipelined 256-lane statistic engine, one result per tick after readout.
    clock = 0
    stats = []
    for complete in read_completions:
        clock = max(clock, complete) + 1
        stats.append(clock)
    return stats, read_completions


def site_dependencies(path):
    if path == "im2col":
        return [set(range(site * 9, (site + 1) * 9)) for site in range(4)]
    return [{i for i, g in enumerate(a * b for a, b in product(ay, ax)) if g}
            for ay, ax in product(AT, repeat=2)]


def anchor_rows(path, starts, whole, delay, selection):
    if delay is None:
        return [whole] * 4, ()
    dependencies = site_dependencies(path)
    chosen = range(4) if selection == "all" else (0,)
    packets = sorted(set.union(*(dependencies[site] for site in chosen)))
    # Return both BF16 issue outputs. Forward complete native subresults
    # and keep the original receiving order for the selected coordinates.
    times = [starts[i] + offset for i in packets for offset in (1, 2)]
    forwarded = greedy_beats(times, 1, 1, Counter())
    returned = {i: forwarded[2 * k + 1] for k, i in enumerate(packets)}
    anchors = [whole] * 4
    for site in chosen:
        anchors[site] = min(whole, max(returned[i] for i in dependencies[site]) + delay)
    return anchors, forwarded



def peak_storage(raw, raw_last, prepared, starts, duration, observed_last, selected, decision, reserve, branch):
    intervals = [(when, raw_last[word], 64) for word, when in raw.items()]
    for i, born in enumerate(prepared):
        retire = starts[i] + duration[i]
        if i in selected:
            wide_until = decision if branch == "compact" else retire
            compact_until = retire if branch == "compact" else decision
            intervals.append((born, max(wide_until, observed_last[i]), WIDE_BYTES))
            intervals.append((born + 1, compact_until, COMPACT_BYTES))
        else:
            intervals.append((born, max(retire, observed_last[i]), WIDE_BYTES))
    return peak(intervals) + reserve


def stage(profile, case, bank, path, source_charge, observer, read_capacity, write_capacity, delay, early_selection):
    raw, users, latency = raw_lifetimes(dict(profile, cache_reads={tuple(w): t for w, t in case["reads"]}), path, bank)
    ready = profile["ready"]
    raw_last = {word: ready[i] - latency for word, i in users.items()}
    per_tile = profile["per_tile"]
    n = len(ready)
    returns, epilogue = (8, 4) if path == "im2col" else (32, 16)
    baseline = issue_immediately(ready, [2] * n)
    deadline = output_ready([baseline[per_tile - 1] + 2, baseline[-1] + 2], returns, epilogue)
    whole = baseline[per_tile - 1] + 2 + returns + epilogue
    primitive, forwarded = anchor_rows(path, baseline, whole, delay, early_selection)
    stats, observed_last = observed(ready, baseline, observer, read_capacity)
    # Observe the earliest useful coordinate. More are available when the last
    # needed statistics finish; full output is always included when it is ready.
    decision = max(min(primitive), stats[-1])
    sites = [i for i, published in enumerate(primitive) if published <= decision]
    wide = [(ready[i], baseline[i] + 2, WIDE_BYTES) for i in range(n)]
    base_peak = peak([(t, raw_last[w], 64) for w, t in raw.items()] + wide)
    output_tap_bytes = 512 * sum(t <= min(whole, decision) for t in forwarded)
    result = dict(decision=decision, stats=stats[-1], anchor=primitive, sites=sites, deadline=deadline,
                  output_tap_bytes=output_tap_bytes,
                  baseline_peak=base_peak, extra_read_beats=0 if observer == "inline" else 2 * n)
    selected_prewrite = [i for i, (_, _, admit) in enumerate(case["compact"]["issued"])
                         if admit and i >= per_tile and baseline[i] >= decision]
    if not selected_prewrite:
        return dict(result, selected=[], status="late")
    # Keep wide writes pinned to the baseline. Speculative compact writes can
    # fill spare slots only. All selected special representations exist by G.
    protected = Counter(ready[i] - 1 for i in range(n))
    fixed_writes = Counter({time: 2 * count for time, count in protected.items()})
    alternative = greedy_beats([ready[i] + 1 for i in selected_prewrite], 1, write_capacity, fixed_writes)
    selected = {i for i, done in zip(selected_prewrite, alternative, strict=True) if done <= decision}
    if not selected:
        return dict(result, selected=[], status="writes")
    reserve = bank["metadata_slots"] * bank["metadata_bytes"]
    duration = [1 if i in selected else 2 for i in range(n)]
    clock = decision
    publication = list(ready)
    for i in sorted(selected):
        clock += source_charge
        publication[i] = max(publication[i], clock)
    compact = issue_immediately(publication, duration)
    assert [t for t in compact if t < decision] == [t for t in baseline if t < decision]
    assert compact[per_tile - 1] == baseline[per_tile - 1]
    result.update(selected=sorted(selected), extra_write_beats=len(selected),
                  compact_bytes=WIDE_BYTES * n - COMPACT_BYTES * len(selected),
                  finish=output_ready([compact[per_tile - 1] + 2, compact[-1] + duration[-1]], returns, epilogue),
                  fallback_peak=peak_storage(raw, raw_last, ready, baseline, [2] * n, observed_last,
                                             selected, decision, reserve, "wide"),
                  compact_peak=peak_storage(raw, raw_last, ready, compact, duration, observed_last,
                                            selected, decision, reserve, "compact"))
    result["status"] = "fit" if result["finish"] <= deadline else "deadline"
    return result


def cache_requests(profile, bank, path, launches):
    """Expand a vector gather into substep reads of 64-byte cache words."""
    width = bank["reduction_words"]
    packets = requests(6, width, width, path)
    for begin, words in zip(launches, packets):
        for index, word in enumerate(words):
            yield begin + index // width, profile["raw"][word][0], word


def preview_measure(profile, bank, path, raw, preview, publication, starts, duration, sizes, latency, reserve):
    normal = [when - latency for when in publication]
    base = list(cache_requests(profile, bank, path, normal))
    extra = list(cache_requests(profile, bank, path, preview))
    two_ports = [Counter((tick, bank) for tick, bank, _ in events) for events in (base, extra)]
    base_reads, preview_reads = two_ports
    combined = base_reads + preview_reads
    aggregate = Counter()
    final = dict(raw)
    for tick, _, word in (*base, *extra):
        assert raw[word] <= tick
        final[word] = max(final[word], tick + 1)
        aggregate[tick] += 1
    raw_intervals = [(when, final[word], 64) for word, when in raw.items()]
    data = [(born, start + cost, size) for born, start, cost, size in zip(publication, starts, duration, sizes, strict=True)]
    scratch = [(start, start + latency + 1, WIDE_BYTES) for start in preview]
    return dict(raw_peak=peak(raw_intervals), share_peak=peak(raw_intervals + data) + reserve,
                scratch_peak=peak(scratch), shared_bank_reads=max(combined.values()),
                main_bank_reads=max(base_reads.values()), preview_bank_reads=max(preview_reads.values()),
                aggregate_reads=max(aggregate.values()), extra_cache_read_bytes=64 * len(extra))


def rebuild_preview(path, profile, case, bank, spec, parent, charge, offset):
    """Re-gather for analysis rather than retaining a complete early operand copy."""
    size = 256
    raw, _, latency = raw_lifetimes(dict(profile, cache_reads={tuple(w): t for w, t in case["reads"]}), path, bank)
    ready = profile["ready"]
    preview = [tick - latency + offset for tick in ready]
    phase = parent["calendar"][path][str(charge)]["wide+wide"]
    per_tile = profile["per_tile"]
    wide = ("wide", "int8")
    n = len(ready)
    returns, epilogue = (8, 4) if path == "im2col" else (32, 16)
    last_stat = preview[-1] + latency + 1
    wide_first = phase["matrix_ends"][0]
    anchor = wide_first + returns + epilogue
    decision = max(last_stat, anchor)
    selected = [use and i >= per_tile and born >= decision for i, ((_, _, use), born)
                in enumerate(zip(case["compact"]["issued"], phase["births"], strict=True))]
    status = dict(decision=decision, stats=last_stat, anchor=[anchor] * 4, sites=list(range(4)),
                  deadline=phase["finish"], selected=[i for i, use in enumerate(selected) if use],
                  status="late", charge=charge, delay=None)
    if not any(selected):
        return status
    args, earliest, _, _ = physical(case, profile, selected, bank, spec, wide, charge, size, path,
                                    "prefix_tap", phase["finish"], decision)
    if earliest > phase["finish"]:
        return dict(status, status="deadline")
    windows, duration, sizes, _, users, _, period, origin, r, v, per_tile, reserve = args
    windows = [Window(when, when) if when < decision else Window(max(decision, window.first), window.last)
               for when, window in zip(phase["births"], windows, strict=True)]
    deadlines = internal_deadlines(phase["finish"], 2, r, v)
    deadlines[0] = min(wide_first, deadlines[0])
    witness, _ = exact(windows, duration, sizes, raw, users, latency, period, origin, deadlines, per_tile, reserve)
    if not witness:
        return dict(status, status="schedule")
    before = lambda xs: [time for time in xs if time < decision]
    assert before(witness["births"]) == before(phase["births"])
    assert before(witness["begins"]) == before(phase["begins"])
    fallback = preview_measure(profile, bank, path, raw, preview, phase["births"], phase["begins"],
                               [2] * n, [WIDE_BYTES] * n, latency, reserve)
    compact = preview_measure(profile, bank, path, raw, preview, witness["births"], witness["begins"],
                              duration, sizes, latency, reserve)
    return dict(status, status="fit", compact_bytes=sum(sizes), finish=output_ready(witness["matrix_ends"], r, v),
                compact_peak=compact["share_peak"] + compact["scratch_peak"],
                fallback_peak=fallback["share_peak"] + fallback["scratch_peak"], preview_fallback=fallback,
                preview_compact=compact, extra_read_beats=compact["extra_cache_read_bytes"] // COMPACT_BYTES,
                extra_write_beats=0, output_tap_bytes=0)



def weight_values(channels, outputs, family):
    if not family.startswith("irregular"):
        return weights(channels, outputs, family)
    signed = family == "irregular-signed"
    draws = Random(51923)
    return [tuple(draws.randrange(-127 if signed else 1, 128) for _ in range(9))
            for _ in range(channels * outputs)]


def numerical(first_bounds, first_values, second_bounds, sites, bias, readout):
    # The candidate is wide for the entire first tile. Only completed output
    # coordinates are usable as anchors. For the other sites keep the original
    # reference interval and roundoff radius, represented as a non-tightening value.
    anchored = []
    for j, ((source, error), value) in enumerate(zip(first_bounds, first_values, strict=True)):
        if j % 4 in sites:
            narrowed = Interval(max(source.lo, value - error.hi), min(source.hi, value - error.lo))
            assert narrowed.lo <= narrowed.hi
            anchored.append((narrowed, error))
        else:
            anchored.append((source, error))
    full = prefix_certificate(first_bounds, first_values, second_bounds, bias, readout)
    partial = suffix(anchored, second_bounds, bias, readout)
    assert full["amplitude"] >= partial["amplitude"]
    return partial


def configuration_grid(spec, previous):
    read = [("inline", 1)]
    read += [(mode, capacity) for mode, capacity in product(("dedicated", "shared"), spec["read_ports_beats"])]
    anchors = [(None, "whole"), *product(spec["early_anchor_ticks"], spec["early_anchor_scopes"])]
    return product(read, spec["write_ports_beats"], previous["descriptor_ticks"], anchors)


def read_archive(path):
    with ZipFile(ROOT / path) as archive:
        return json.loads(gzip.decompress(archive.read("cases.json.gz")))


def find_best(quality, rows, charge, readout, k, capacity, bank_budget):
    options = []
    for key, row in rows.items():
        if row["charge"] != charge or row["status"] != "fit":
            continue
        if max(row["fallback_peak"], row["compact_peak"]) > capacity:
            continue
        if key.startswith("preview/") and max(row["preview_fallback"]["shared_bank_reads"],
                                                 row["preview_compact"]["shared_bank_reads"]) > bank_budget:
            continue
        metric = quality[key][readout]["certificate"]
        if metric["bound"] * k <= metric["amplitude"]:
            options.append((row["compact_bytes"], row["finish"], row["extra_read_beats"],
                            row["extra_write_beats"], row["output_tap_bytes"], key))
    return min(options, default=None)


def replay(spec):
    parent = json.loads((ROOT / spec["receiver_protocol"]).read_text())
    old = read_archive(spec["receiver_evidence"])
    precision_menu = read_archive(parent["previous_evidence"])
    assert old["protocol_sha256"] == sha256((ROOT / spec["receiver_protocol"]).read_bytes()).hexdigest()
    previous = json.loads((ROOT / parent["previous_protocol"]).read_text())
    bank = json.loads((ROOT / previous["banked_protocol"]).read_text())
    upstream = json.loads((ROOT / previous["upstream_protocol"]).read_text())
    captures, profiles = {}, {}
    for name, key, case, mask, tiles, outputs, _ in witness_inputs(upstream, bank):
        captures[case["label"][0]] = (tiles, outputs)
        if name.endswith("/coallocated"):
            profiles[key[0]] = (key[1], case)
    results, calendars = {}, {}
    references = {}
    for path, (setting, case) in profiles.items():
        profile = while_live(bank, setting, path)
        assert profile is not None
        rows = {}
        for (observer, read_capacity), write_capacity, charge, (delay, early_selection) in configuration_grid(spec, previous):
            key = f"{observer}/{read_capacity}/{write_capacity}/{charge}/{delay}/{early_selection}"
            info = stage(profile, case, bank, path, charge, observer, read_capacity, write_capacity, delay, early_selection)
            rows[key] = dict(info, charge=charge, delay=delay)
            assert info["deadline"] == old["calendar"][path]["256/0/prefix_safe"]["deadline"]
        for charge, offset in product(previous["descriptor_ticks"], spec["preview_offsets"]):
            key = f"preview/{charge}/{offset}"
            rows[key] = rebuild_preview(path, profile, case, bank, spec, precision_menu, charge, offset)
        calendars[path] = rows
        results[path] = []
        for (label, (tiles, outputs)), family in product(captures.items(), [*previous["families"], *spec["extra_weights"]]):
            filters = weight_values(len(tiles[0]) // 8, outputs, family)
            per_tile = profile["per_tile"]
            safe = [False] * per_tile
            first_reference, first_modes = tile_values(path, tiles[0], safe, filters, outputs, [WIDE])
            second_reference, _ = tile_values(path, tiles[1], safe, filters, outputs, [WIDE])
            reference = (first_reference, second_reference)
            if (label, family) in references:
                assert reference == references[label, family]
            references[label, family] = reference
            bias = max(abs(value) for values in reference for value in values) // 2
            first_bounds = tile_certificate(path, tiles[0], safe, filters, outputs, WIDE, 256)
            cached, quality = {}, {}
            for key, row in rows.items():
                if row["status"] != "fit":
                    continue
                chosen = tuple(row["selected"])
                if chosen not in cached:
                    positions = set(chosen)
                    mask = [i in positions for i in range(per_tile, 2 * per_tile)]
                    second_bounds = tile_certificate(path, tiles[1], mask, filters, outputs, "int8", 256)
                    standard, second_modes = tile_values(path, tiles[1], mask, filters, outputs, ["int8"])
                    assert standard == second_reference
                    truth = outputs_at_cuts(reference, (first_modes[WIDE], second_modes["int8"]), bias)
                    cached[chosen] = (second_bounds, truth)
                second_bounds, truth = cached[chosen]
                quality[key] = {}
                for readout in parent["readouts"]:
                    certificate = numerical(first_bounds, first_modes[WIDE], second_bounds, row["sites"], bias, readout)
                    exact = truth[readout]
                    assert certificate["bound"] >= exact["error"] and certificate["amplitude"] <= exact["amplitude"]
                    quality[key][readout] = dict(certificate=certificate, exact=exact)
            best = {}
            for charge, k, cut, capacity, ports in product(previous["descriptor_ticks"], parent["quality_tolerances"],
                                                           parent["readouts"], spec["capacity_bytes"], spec["cache_bank_ports"]):
                best[f"{charge}/{k}/{cut}/{capacity}/{ports}"] = find_best(quality, rows, charge, cut, k, capacity, ports)
            results[path].append(dict(capture=label, family=family, quality=quality, best=best))
        print(path, 'physical schedules', len(rows), 'numerical fixtures', len(results[path]), flush=True)
    return dict(results=results, calendars=calendars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    checks = independent_controls()
    print('independent port-service schedules', checks, flush=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), checks=checks, **replay(json.loads(protocol)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
