"""Replay causal low-bit admission with finite operand storage and metadata service."""

import argparse
from collections import defaultdict
import gzip
from itertools import product
import json
from pathlib import Path

from compact_variance_observer import observer, quantizer_step
from conv_receiver_energy import inputs, prepare


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/compact-observer-feeder-20261216/protocol.json"
POLICIES = ("wide", "await", "at_issue", "regenerate")
TOKEN_BYTES = 256
RAW_BYTES = 512
CODE_BYTES = 256
PATHS = ("im2col", "winograd")


def descriptor(matrix):
    outputs = []
    for first in range(0, len(matrix), 4):
        row = next((row for row in matrix[first:first + 4] if any(row)), matrix[first])
        outputs.append((min(row), max(row), sum(row), sum(x * x for x in row)))
    return tuple(outputs)


def packets(spec):
    _, source, named, captures = inputs()
    numeric = json.loads((ROOT / spec["numeric_protocol"]).read_bytes())
    numeric["residual_fraction_bits"] = [spec["residual_fraction_bits"]]
    numeric["weight_variance_bits"] = spec["weight_variance_bits"]
    cases = defaultdict(dict)
    bits = spec["activation_bits"]
    chosen_observer = f"shift_square/{spec['residual_fraction_bits']}"
    for row in named:
        if row["bits"] != bits:
            continue
        key, family, path = tuple(row["key"]), row["family"], row["path"]
        matrices, operands, errors = prepare(captures[key], family, source["active_outputs"], bits, path)
        native = []
        signatures = []
        for matrix, x, e in zip(matrices, operands, errors, strict=True):
            step = quantizer_step(x, bits)
            actual, choices = observer(matrix, x, e, step, numeric)
            native.append((actual, choices[chosen_observer]))
            signatures.append(descriptor(matrix))
        count = len(native) // 4 if path == "im2col" else len(native)
        assert all(value == signatures[i % count] for i, value in enumerate(signatures))
        cases[key, family][path] = dict(packets=native, budget=row["amplitude"] // spec["tolerance_denominator"],
                                       signatures=signatures[:count])
    grouped = defaultdict(list)
    for (key, family), modes in cases.items():
        assert set(modes) == set(PATHS)
        assert modes["im2col"]["budget"] == modes["winograd"]["budget"]
        grouped[key[0], family].append((key, modes))
    for (model, family), items in sorted(grouped.items()):
        limit = spec["cohort_tiles"]
        for start in range(0, len(items), limit):
            cohort = items[start:start + limit]
            for path in PATHS:
                first = cohort[0][1][path]["signatures"]
                assert all(views[path]["signatures"] == first for _, views in cohort)
            yield (model, family, start), cohort


def one_check(box, proposed, budget):
    combined = [(a + c, b + d) for (a, b), (c, d) in zip(box, proposed, strict=True)]
    return combined, all(max(abs(lo), abs(hi)) <= budget for lo, hi in combined)


def peak(epochs):
    changes = defaultdict(int)
    for start, stop, amount in epochs:
        assert start <= stop and amount >= 0
        changes[start] += amount
        changes[stop] -= amount
    usage = peak_value = 0
    for tick in sorted(changes):
        usage += changes[tick]
        assert usage >= 0
        peak_value = max(usage, peak_value)
    assert usage == 0
    return peak_value


def simulate(tiles, path, budget, result_budget, issue, probe, metadata_mode, metadata_bytes, policy,
             raw_limit=None, cache_entries=0):
    enabled = policy != "wide"
    simultaneous_code = CODE_BYTES if policy in ("await", "at_issue") else 0
    scratch = CODE_BYTES if policy == "regenerate" else 0
    meta = metadata_bytes if enabled and metadata_mode != "warm" else 0
    cache_bytes = meta * cache_entries
    slot = RAW_BYTES + simultaneous_code + meta
    capacity = (budget - scratch - cache_bytes) // slot
    if raw_limit is not None:
        capacity = min(capacity, raw_limit)
    if capacity <= 0:
        return None
    winograd = path == "winograd"
    result_size = 512 * (20 if winograd else 4)
    result_slots = result_budget // result_size
    assert result_slots > 0
    raw_port = meta_port = observer = matrix = returns = vector = 0
    released = []
    raw_epochs, output_epochs, trace = [], [], []
    output_times = []
    narrowed = late = published = sensed = 0
    reread = matrix_bytes = misses = hits = 0
    delayed_releases = stale_metadata = 0
    meta_slots = (meta + TOKEN_BYTES - 1) // TOKEN_BYTES
    cache = {}
    shares_port = metadata_mode.startswith("shared")
    holds_slot = metadata_mode == "independent_hold"
    for tile, case in enumerate(tiles):
        # The frontend is priced by a common source epoch and a tile-atomic
        # Winograd preparation gate. Source gathering before this boundary
        # is not reconstructed from the capture.
        front = 16 * (tile + 1) + (16 if winograd else 0)
        bound = [(0, 0)] * len(case["packets"][0][0])
        measured = [0] * len(bound)
        tile_start = None
        result_gate = output_times[-result_slots] if len(output_times) >= result_slots else 0
        for index, (actual, box) in enumerate(case["packets"]):
            owner = released[-capacity] if len(released) >= capacity else 0
            start = max(front, raw_port, owner)
            raw_done = start + RAW_BYTES // TOKEN_BYTES
            descriptor_id = index % len(case["signatures"])
            hit = descriptor_id in cache
            missing = bool(meta) and not hit
            if cache_entries and metadata_mode == "shared_lru":
                if hit:
                    cache.pop(descriptor_id)
                elif len(cache) == cache_entries:
                    cache.pop(next(iter(cache)))
                cache[descriptor_id] = True
            elif cache_entries and metadata_mode == "shared_pin" and descriptor_id < cache_entries:
                cache[descriptor_id] = True
            misses += missing
            hits += hit
            if shares_port:
                metadata_ready = raw_done + (meta_slots if missing else 0)
                raw_port = metadata_ready
            elif metadata_mode.startswith("independent"):
                metadata_ready = max(start, meta_port) + meta_slots
                meta_port = metadata_ready
                raw_port = raw_done
            else:
                metadata_ready = start
                raw_port = raw_done
            wide_start = max(raw_done, matrix, result_gate)
            ready = max(raw_done, metadata_ready, observer) + probe
            use = False
            actual_start = wide_start
            regenerated = RAW_BYTES // TOKEN_BYTES if policy == "regenerate" else 0
            if enabled:
                # The nonblocking mode never issues a futile probe. The
                # waiting mode pays every projected decision before issue.
                if policy == "await" or ready <= wide_start:
                    observer = ready
                    sensed += 1
                    published += ready <= wide_start
                    tentative, safe = one_check(bound, box, case["budget"])
                    if policy == "await":
                        actual_start = max(actual_start, ready)
                    if safe and issue + regenerated <= 2 * issue:
                        use = True
                        bound = tentative
                else:
                    late += 1
            if tile_start is None:
                tile_start = actual_start
            if use:
                narrowed += 1
                matrix_bytes += CODE_BYTES
                matrix = actual_start + regenerated + issue
                reread += RAW_BYTES if regenerated else 0
                measured = [a + b for a, b in zip(measured, actual, strict=True)]
            else:
                matrix_bytes += RAW_BYTES
                matrix = actual_start + 2 * issue
            assert max(map(abs, measured)) <= case["budget"]
            release = max(matrix, metadata_ready) if holds_slot else matrix
            delayed_releases += release > matrix
            # A transfer may complete after a new record reuses its slot.
            # The tagged contract discards that stale per-packet copy.
            # An independently reserved cache fill remains valid.
            stale_metadata += bool(meta) and metadata_ready > release
            released.append(release)
            raw_epochs.append((start, release, slot))
            trace.append((tile, index, front, start, raw_done, metadata_ready, ready,
                          wide_start, actual_start, matrix, use, missing, release))
        returns = max(returns, matrix) + (16 if winograd else 4) * 2
        vector = max(vector, returns) + (16 if winograd else 4)
        output_times.append(vector)
        output_epochs.append((tile_start, vector, result_size))
    raw_peak = scratch + cache_bytes + peak(raw_epochs)
    output_peak = peak(output_epochs)
    assert raw_peak <= budget and output_peak <= result_budget
    return dict(last=vector, first=output_times[0], raw_peak=raw_peak, result_peak=output_peak,
                narrowed=narrowed, late=late, timely=published, observed=sensed,
                matrix_bytes=matrix_bytes, metadata_bytes=misses * meta, metadata_hits=hits,
                local_reread_bytes=reread, raw_slots=capacity, raw_slot_bytes=slot,
                converter_scratch=scratch, descriptor_cache_bytes=cache_bytes,
                delayed_releases=delayed_releases, stale_metadata=stale_metadata,
                trace=trace, retire=output_times)


def independent_audit(result, tiles, path, budget, result_budget, issue, probe, metadata_mode,
                      metadata_bytes, policy, cache_entries=0):
    """Reconstruct stage dependencies and occupancy from the completed trace."""
    events = result["trace"]
    capacity = result["raw_slots"]
    enabled = policy != "wide"
    meta = metadata_bytes if enabled and metadata_mode != "warm" else 0
    transfer = (meta + TOKEN_BYTES - 1) // TOKEN_BYTES
    slot = RAW_BYTES + (CODE_BYTES if policy in ("await", "at_issue") else 0) + meta
    scratch = CODE_BYTES if policy == "regenerate" else 0
    cache_bytes = meta * cache_entries
    assert 0 < capacity <= (budget - scratch - cache_bytes) // slot
    assert result["raw_slot_bytes"] == slot and result["converter_scratch"] == scratch
    winograd = path == "winograd"
    endpoints = []
    previous_matrix = previous_raw = previous_meta = 0
    observed_end = accesses = missed = early = 0
    raw_states = []
    starts = []
    history = []
    hits = 0
    delayed = stale = 0
    cursor = 0
    for tile, case in enumerate(tiles):
        measured = [0] * len(case["packets"][0][0])
        bound = [(0, 0)] * len(measured)
        starts.append(events[cursor][8])
        for index, (actual, box) in enumerate(case["packets"]):
            (t, i, front, start, raw_done, metadata_end, decision, wide_start, execute, end,
             narrow, missing, release) = events[cursor]
            assert (t, i) == (tile, index)
            ownership = events[cursor - capacity][-1] if cursor >= capacity else 0
            assert start == max(front, previous_raw, ownership) and raw_done - start == 2
            descriptor_id = index % len(case["signatures"])
            if metadata_mode == "shared_lru":
                hit = descriptor_id in list(dict.fromkeys(reversed(history)))[:cache_entries]
            elif metadata_mode == "shared_pin":
                hit = descriptor_id < cache_entries and descriptor_id in history
            else:
                hit = False
            history.append(descriptor_id)
            hits += hit
            assert missing == (bool(meta) and not hit)
            expected_metadata = (raw_done + (transfer if missing else 0) if metadata_mode.startswith("shared") else
                                 max(start, previous_meta) + transfer if metadata_mode.startswith("independent") else
                                 start)
            assert metadata_end == expected_metadata
            previous_meta = metadata_end
            previous_raw = metadata_end if metadata_mode.startswith("shared") else raw_done
            assert decision == max(metadata_end, raw_done, observed_end) + probe
            assert execute >= max(previous_matrix, raw_done) and execute >= wide_start
            if policy != "await":
                assert execute == wide_start
            observed = enabled and (policy == "await" or decision <= wide_start)
            if observed:
                accesses += 1
                early += decision <= wide_start
                observed_end = decision
            elif enabled:
                missed += 1
            proposed = [(lo + add_lo, hi + add_hi)
                        for (lo, hi), (add_lo, add_hi) in zip(bound, box, strict=True)]
            low_duration = issue + (2 if policy == "regenerate" else 0)
            assert narrow == (observed and low_duration <= 2 * issue
                              and all(lo >= -case["budget"] and hi <= case["budget"]
                                      for lo, hi in proposed))
            if narrow:
                assert decision <= execute
                assert end - execute == low_duration
                measured = [a + b for a, b in zip(measured, actual, strict=True)]
                bound = proposed
            else:
                assert end - execute == 2 * issue
            assert max(map(abs, measured)) <= case["budget"]
            assert release == (max(end, metadata_end) if metadata_mode == "independent_hold" else end)
            delayed += release > end
            stale += bool(meta) and metadata_end > release
            raw_states.append((start, release, slot))
            previous_matrix = end
            cursor += 1
        endpoints.append(previous_matrix)
    assert cursor == len(events)
    r = v = 0
    finish = []
    for time in endpoints:
        r = max(r, time) + (32 if winograd else 8)
        v = max(v, r) + (16 if winograd else 4)
        finish.append(v)
    assert finish == result["retire"]
    assert result["last"] == v and result["first"] == finish[0]
    assert result["observed"] == accesses and result["late"] == missed and result["timely"] == early
    slab = 512 * (20 if winograd else 4)
    assert result["result_peak"] == peak(zip(starts, finish, [slab] * len(finish), strict=True)) <= result_budget
    assert result["raw_peak"] == scratch + cache_bytes + peak(raw_states) <= budget
    assert sum(event[-3] for event in events) == result["narrowed"]
    assert result["metadata_bytes"] == sum(event[-2] for event in events) * meta
    assert result["metadata_hits"] == hits
    assert result["delayed_releases"] == delayed and result["stale_metadata"] == stale


def score(spec):
    cases, witnesses = [], {}
    checked = 0
    for cohort, rows in packets(spec):
        for path in PATHS:
            tiles = [modes[path] for _, modes in rows]
            for budget, issue in product(spec["argument_budgets"], spec["issue_service"]):
                result_budget = spec["result_budget"]
                wide = simulate(tiles, path, budget, result_budget, issue, 0, "warm", 0, "wide")
                assert wide is not None
                independent_audit(wide, tiles, path, budget, result_budget, issue, 0, "warm", 0, "wide")
                equal_capacity = {wide["raw_slots"]: wide}
                base_settings = [(delay, contract, policy, 0)
                                 for delay, contract, policy in product(spec["observer_delays"],
                                                                        spec["metadata_contracts"], POLICIES[1:])]
                cached_settings = [(delay, contract, "at_issue", entries)
                                   for delay, contract, entries in product(spec["observer_delays"],
                                       ("shared_lru", "shared_pin"), spec["descriptor_cache_entries"])]
                for delay, contract, policy, entries in base_settings + cached_settings:
                    sizes = [0] if contract == "warm" else spec["metadata_bytes"]
                    for metadata in sizes:
                        result = simulate(tiles, path, budget, result_budget, issue, delay,
                                          contract, metadata, policy, cache_entries=entries)
                        setting = (cohort, path, budget, issue, delay, contract, metadata, policy, entries)
                        if result is None:
                            cases.append(dict(setting=setting, unavailable=True))
                            continue
                        independent_audit(result, tiles, path, budget, result_budget, issue,
                                          delay, contract, metadata, policy, entries)
                        checked += len(result["trace"])
                        capacity = result["raw_slots"]
                        if capacity not in equal_capacity:
                            equal_capacity[capacity] = simulate(tiles, path, budget, result_budget,
                                                                issue, 0, "warm", 0, "wide", capacity)
                        matched_wide = equal_capacity[capacity]
                        # Componentwise dominance applies only when extra
                        # ownership does not reduce raw concurrency and
                        # metadata does not occupy a producer token.
                        dominance = policy != "await" and contract in ("warm", "independent")
                        if dominance:
                            for low, exact in zip(result["trace"], matched_wide["trace"], strict=True):
                                assert low[4] <= exact[4] and low[9] <= exact[9] and low[-1] <= exact[-1]
                            assert all(low <= exact for low, exact in zip(result["retire"], matched_wide["retire"], strict=True))
                        case = {k: v for k, v in result.items() if k not in ("trace", "retire")}
                        cases.append(dict(setting=setting, wide=wide["last"], wide_first=wide["first"],
                                          matched_wide=matched_wide["last"], wide_bytes=wide["matrix_bytes"],
                                          dominance=dominance, **case))
                        if result["last"] < wide["last"] or result["last"] > wide["last"]:
                            direction = "gain" if result["last"] < wide["last"] else "loss"
                            key = f"{path}/{policy}/{contract}/{direction}"
                            saved = abs(result["last"] - wide["last"])
                            if key not in witnesses or saved > witnesses[key]["difference"]:
                                witnesses[key] = dict(setting=setting, difference=saved, wide=wide, candidate=result)
    return dict(cases=cases, witnesses=witnesses, audited_packet_events=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = score(json.loads(PROTOCOL.read_bytes()))
    output.mkdir(parents=True, exist_ok=False)
    data = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    (output / "cases.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(json.dumps(dict(cases=len(report["cases"]), audited=report["audited_packet_events"])), flush=True)


if __name__ == "__main__":
    main()
