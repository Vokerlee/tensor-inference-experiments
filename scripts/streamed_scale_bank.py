"""A causal scale-bank observer with priced 32-value word projections."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from banked_compact_observer import while_live
from conv_budgeted_issues import UNIT, blocks, minimum_header, round_group
from observer_staging_cost import weight_values
from ordered_buffer_flow import raw_lifetimes
from receiver_certificate_frontier import prefix_certificate
from service_duration_frontier import witness_inputs
from source_reuse_observer import (
    WORD, common_schedule, fixed_observer, memory, packet_words, read_archive, use_groups,
)
from spatial_readout_frontier import WIDE, outputs_at_cuts, tile_values


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/streamed-scale-bank-20261217/protocol.json"
WORD_LANES = 32


@dataclass(frozen=True)
class Job:
    word: tuple
    source: tuple
    level: int
    scales: int
    release: int


def nearest_pair(value, step):
    """Reuse the fine quotient and remainder for the next dyadic scale."""
    quotient, fraction = divmod(abs(value), step)
    fine = quotient + (2 * fraction > step or (2 * fraction == step and quotient % 2 == 1))
    coarse, odd = divmod(quotient, 2)
    coarse += odd and (fraction > 0 or coarse % 2 == 1)
    if value < 0:
        fine, coarse = -fine, -coarse
    return fine, coarse


def exact_word_residual(values, exponent):
    step = 1 << (exponent - UNIT)
    signed = absolute = 0
    for value in values:
        q, _ = nearest_pair(value, step)
        residual = q * step - value
        signed += residual
        absolute += abs(residual)
    return signed, absolute


def adjacent_word_residual(values, exponent):
    step = 1 << (exponent - UNIT)
    fine_sum = fine_abs = coarse_sum = coarse_abs = 0
    for value in values:
        fine, coarse = nearest_pair(value, step)
        low, high = fine * step - value, coarse * (2 * step) - value
        fine_sum += low
        fine_abs += abs(low)
        coarse_sum += high
        coarse_abs += abs(high)
    return (fine_sum, fine_abs), (coarse_sum, coarse_abs)


def independent_controls():
    tests = 0
    for value, k in product(range(-64, 65), range(7)):
        step = 1 << k
        fine, coarse = nearest_pair(value, step)
        assert (fine, coarse) == (round(value / step), round(value / (2 * step)))
        tests += 1
    # Delayed larger values must close an insufficient bank even if a
    # smaller speculative scale already produced a finite statistic.
    _, fractional = round_group([1 << 29, 1 << 31], 8)
    base = minimum_header(1 << 29, UNIT, 127)
    final = minimum_header(1 << 31, UNIT, 127)
    assert final - base == 2 and exact_word_residual([1 << 29, 1 << 31], final) == (
        sum(fractional), sum(map(abs, fractional)))
    return tests + 1


def input_words(rows, tiles):
    words = {}
    per_tile = len(rows) // len(tiles)
    filters = weight_values(256, 4, "positive")
    for t, tile in enumerate(tiles):
        for i, (values, _, _) in enumerate(blocks(tile, filters, 4, "im2col")):
            for j, word in enumerate(rows[t * per_tile + i]):
                fragment = tuple(values[j * WORD_LANES:(j + 1) * WORD_LANES])
                assert len(fragment) == WORD_LANES
                if word in words:
                    assert fragment == words[word]
                else:
                    words[word] = fragment
    return words


def create_jobs(groups, born, data, requested, count, paired):
    """Open a bank only when the first nonzero fragment batch has arrived."""
    opening, bases, jobs = {}, {}, []
    wanted = set(requested)
    for source in groups:
        arrivals = sorted((born[word], word) for word in source)
        nonzero = [(tick, word) for tick, word in arrivals if any(data[word])]
        if not nonzero:
            opening[source] = arrivals[-1][0]
            bases[source] = None
            continue
        first = nonzero[0][0]
        peak = max(abs(value) for tick, word in nonzero if tick == first for value in data[word])
        base = minimum_header(peak, UNIT, 127)
        opening[source] = first + 1
        bases[source] = base
        for tick, word in nonzero:
            levels = count if source in wanted else 1
            step = 2 if paired else 1
            for level in range(0, levels, step):
                jobs.append(Job(word, source, level, min(step, levels - level), max(tick, first + 1)))
    jobs.sort(key=lambda job: (job.release, job.word, job.level))
    return jobs, opening, bases


def dispatch(jobs, units, born, scratch_rate):
    """Replay ready jobs with at most one update per source/scale per cycle."""
    waiting, starts, index = [], [], 0
    tick = jobs[0].release if jobs else 0
    while index < len(jobs) or waiting:
        while index < len(jobs) and jobs[index].release <= tick:
            waiting.append(jobs[index])
            index += 1
        if not waiting:
            tick = jobs[index].release
            continue
        written, cached = set(), set()
        rest = []
        served = 0
        for job in waiting:
            target = (job.source, job.level)
            reread = born[job.word] < tick
            needs_slot = reread and job.word not in cached
            can_send = served < units and target not in written and (not needs_slot or len(cached) < scratch_rate)
            if not can_send:
                rest.append(job)
                continue
            starts.append((tick, job))
            written.add(target)
            served += 1
            if reread:
                cached.add(job.word)
        waiting = rest
        tick += 1
    assert len(starts) == len(jobs)
    return starts


def records(groups, data, born, opening, bases, starts, requested, count, fraction):
    """Execute the scheduled word reductions in bounded signed 64-bit fields."""
    last = {key: max(born[w] for w in key) for key in groups}
    state = {key: [0, 0] for key in groups}
    residual = {key: [[0, 0] for _ in range(count)] for key in requested}
    invalid, source_last = set(), {}
    shifts = {key: max(0, (base if base is not None else UNIT) - UNIT - fraction) for key, base in bases.items()}
    for tick, job in starts:
        word, key = job.word, job.source
        values = data[word]
        assert tick >= born[word]
        shift = shifts[key]
        step = 1 << shift
        if job.level == 0:
            previous = state[key]
            state[key] = [previous[0] + sum(values), previous[1] + sum(map(abs, values))]
            if any(value % step for value in values) or any(abs(value) // step >= 1 << 63 for value in state[key]):
                invalid.add(key)
        if key in residual:
            exponent = bases[key] + job.level
            updated = adjacent_word_residual(values, exponent) if job.scales == 2 else (exact_word_residual(values, exponent),)
            for i, spec in enumerate(updated, job.level):
                previous = residual[key][i]
                residual[key][i] = [a + b for a, b in zip(previous, spec, strict=True)]
                if any(value % step or abs(value) // step >= 1 << 63 for value in residual[key][i]):
                    invalid.add(key)
        source_last[key] = tick + 1
    complete, observations, table = {}, {}, {}
    for key in groups:
        completion = max(last[key], source_last.get(key, opening[key])) + 1
        complete[key] = completion
        values = [value for word in key for value in data[word]]
        assert tuple(state[key]) == (sum(values), sum(map(abs, values)))
        maximum = max(map(abs, values))
        actual = minimum_header(maximum, UNIT, 127) if maximum else bases[key]
        offset = actual - bases[key] if actual is not None else 0
        assert offset >= 0
        shared = key in requested and offset < count and key not in invalid
        chosen = residual[key][offset] if shared else [0, 0]
        if shared:
            _, independent = round_group(values, 8)
            assert chosen == [sum(independent), sum(map(abs, independent))]
        fields = tuple(state[key] + chosen)
        bits = max(abs(value >> shifts[key]).bit_length() + 1 for value in fields)
        table[key] = ((fields, bits), None)
        observations[key] = dict(offset=offset, supported=shared, valid=key not in invalid)
    return table, observations, complete, source_last


def fanout_times(groups, ready, units):
    """One bounded packet-certificate update per assigned accumulator lane."""
    time = used = 0
    last = {}
    for source in sorted(groups, key=lambda group: (ready[group], group)):
        if time < ready[source]:
            time, used = ready[source], 0
        for _ in groups[source]:
            last[source] = time + 1
            used += 1
            if used == units:
                time += 1
                used = 0
    return last


def occupation(groups, starts, born, opening, completed, updates, requested, count, cfg):
    launches = defaultdict(set)
    for tick, job in starts:
        launches[job.word].add(tick)
    held = []
    read_cycles = Counter()
    write_cycles = Counter()
    for word, use in launches.items():
        end = max(use)
        if end > born[word]:
            held.append((born[word], end + 1, WORD))
            write_cycles[born[word]] += 1
        for tick in use:
            if tick > born[word]:
                read_cycles[tick] += 1
    retained = [(opening[key], completed[key], 32 + 16 * (count if key in requested else 0)) for key in groups]
    descriptors = [(completed[key], updates[key], WORD) for key in groups]
    terminal_state = [(min(completed.values()), max(updates.values()) + 1, cfg["certificate_state_bytes"])]
    stats = dict(fragment_write_bytes=sum(write_cycles.values()) * WORD,
                 fragment_read_bytes=sum(read_cycles.values()) * WORD,
                 fragment_write_port=max(write_cycles.values(), default=0),
                 fragment_read_port=max(read_cycles.values(), default=0),
                 descriptor_write_bytes=len(groups) * WORD, descriptor_read_bytes=len(groups) * WORD)
    return held + retained + descriptors + terminal_state, stats


def switched_schedule(profile, case, rows, bank, staging, phase, charge, gate, support):
    trial = dict(case, compact=dict(case["compact"], issued=[
        (seen, end, flag and support[row]["supported"])
        for row, (seen, end, flag) in zip(rows, case["compact"]["issued"], strict=True)
    ]))
    return common_schedule("im2col", profile, trial, bank, staging, phase, charge, gate)


def fit(profile, rows, raw, phase, scheduled, decision, intervals, cap):
    if scheduled is None:
        return dict(status="no_suffix")
    size = len(rows)
    wide = dict(phase, durations=[2] * size, payloads=[512] * size)
    fallback, compact = (memory(profile, rows, raw, schedule, {}, intervals, decision, scheduled["reserve"], 1, 8)
                         for schedule in (wide, scheduled))
    accepted = max(fallback["total"], compact["total"]) <= cap
    return dict(status="fit" if accepted else "capacity", selected=scheduled["selected"],
                finish=scheduled["finish"], bytes=scheduled["bytes_sent"], wide=fallback, compact=compact)



def evaluate(capture, rows, cache, chosen, exponent, family, outputs, readouts):
    per_tile = len(rows) // 2
    filters = weight_values(256, outputs, family)
    empty = [False] * per_tile
    selected = [i in chosen for i in range(per_tile, len(rows))]
    first_ref, first = tile_values("im2col", capture[0], empty, filters, outputs, [WIDE])
    second_ref, second = tile_values("im2col", capture[1], selected, filters, outputs, ["int8"])
    peak = max(abs(value) for values in (first_ref, second_ref) for value in values)
    bias = peak // 2
    truth = outputs_at_cuts((first_ref, second_ref), (first[WIDE], second["int8"]), bias)
    left, first_bits = fixed_observer("im2col", capture[0], rows[:per_tile], cache, empty, filters,
                                     outputs, exponent, 32)
    right, second_bits = fixed_observer("im2col", capture[1], rows[per_tile:], cache, selected, filters,
                                        outputs, exponent, 32)
    if left is None or right is None:
        return dict(status="overflow", truth=truth, moment_bits=max(first_bits, second_bits))
    result = {cut: prefix_certificate(left, first[WIDE], right, bias, cut) for cut in readouts}
    for cut in readouts:
        assert result[cut]["bound"] >= truth[cut]["error"] and result[cut]["amplitude"] <= truth[cut]["amplitude"]
    return dict(status="bounded", proof=result, truth=truth, moment_bits=max(first_bits, second_bits))


def replay(cfg):
    prior = json.loads((ROOT / cfg["source_protocol"]).read_text())
    old = read_archive(cfg["source_evidence"])
    assert old["protocol_sha256"] == sha256((ROOT / cfg["source_protocol"]).read_bytes()).hexdigest()
    staging = json.loads((ROOT / prior["staging_protocol"]).read_text())
    receiver = json.loads((ROOT / staging["receiver_protocol"]).read_text())
    branch = json.loads((ROOT / receiver["previous_protocol"]).read_text())
    reference = read_archive(receiver["previous_evidence"])
    bank = json.loads((ROOT / branch["banked_protocol"]).read_text())
    upstream = json.loads((ROOT / branch["upstream_protocol"]).read_text())
    cases, found = {}, None
    for name, key, case, _, tiles, outputs, _ in witness_inputs(upstream, bank):
        label = case["label"][0]
        cases[label] = tiles, outputs
        if name == "im2col/coallocated":
            found = key[1], case
    assert found is not None
    setting, case = found
    profile = while_live(bank, setting, "im2col")
    assert profile is not None
    rows = packet_words(profile, bank, "im2col")
    groups = use_groups(rows)
    raw, _, latency = raw_lifetimes(dict(profile, cache_reads={tuple(w): t for w, t in case["reads"]}), "im2col", bank)
    per_tile = profile["per_tile"]
    assert latency == 1 and len(groups) == old["views"]["im2col"]["signed_views"]
    working = {}
    schedules = {}
    numerical_cache = {}
    for capture, (tiles, outputs) in cases.items():
        data = input_words(rows, tiles)
        trials = []
        phase = reference["calendar"]["im2col"]["0"]["wide+wide"]
        anchor = phase["matrix_ends"][0] + 12
        variants = [("scalar", k) for k in cfg["scale_candidates"]]
        variants += [("paired", k) for k in cfg["scale_candidates"] if k > 1]
        for (engine, width), units, gate in product(variants, cfg["word_projection_units"], cfg["decision_ticks"]):
            if gate < anchor:
                continue
            requested = {row for i, (row, (_, _, admit), born) in enumerate(
                zip(rows, case["compact"]["issued"], phase["births"], strict=True)
            ) if i >= per_tile and admit and born - latency >= gate}
            jobs, openings, bases = create_jobs(groups, raw, data, requested, width, engine == "paired")
            starts = dispatch(jobs, units, raw, cfg["scratch_words_per_tick"])
            table, support, completed, _ = records(groups, data, raw, openings, bases, starts, requested, width,
                                                   cfg["moment_fraction_bits"])
            omitted = len(requested) - sum(support[key]["supported"] for key in requested)
            for updates in cfg["source_updates_per_tick"]:
                last = fanout_times(groups, completed, updates)
                decision = max(last.values()) + 1
                intervals, traffic = occupation(groups, starts, raw, openings, completed, last, requested, width, cfg)
                config = dict(engine=engine, width=width, units=units, updates=updates, gate=gate,
                              observer_ready=decision, requested=len(requested), unsupported=omitted,
                              word_jobs=len(jobs), projections=sum(j.scales for j in jobs), traffic=traffic)
                valid = all(row["valid"] for row in support.values())
                key = (gate, tuple(support[row]["supported"] for row in rows))
                for charge in branch["descriptor_ticks"]:
                    trial = dict(config, charge=charge)
                    if not valid or decision > gate:
                        trial["status"] = "numeric_guard" if not valid else "observer_deadline"
                    elif traffic["fragment_write_port"] > cfg["scratch_words_per_tick"]:
                        trial["status"] = "scratch_write_port"
                    else:
                        schedule_key = key, charge
                        wide = reference["calendar"]["im2col"][str(charge)]["wide+wide"]
                        if schedule_key not in schedules:
                            schedules[schedule_key] = switched_schedule(profile, case, rows, bank, staging,
                                                                         wide, charge, gate, support)
                        trial.update(fit(profile, rows, raw, wide, schedules[schedule_key], gate,
                                         intervals, cfg["capacity_bytes"]))
                    if trial["status"] == "fit":
                        selected = tuple(trial["selected"])
                        numeric_key = capture, selected
                        if numeric_key not in numerical_cache:
                            numerical_cache[numeric_key] = {
                                family: evaluate(tiles, rows, table, selected, cfg["certificate_exponent"],
                                                 family, outputs, receiver["readouts"])
                                for family in [*branch["families"], *staging["extra_weights"]]
                            }
                        trial["metrics"] = numerical_cache[numeric_key]
                    trials.append(trial)
        working[capture] = trials
        print(capture, "trials", len(trials), "statuses", dict(Counter(row["status"] for row in trials)), flush=True)
    return dict(cases=working, source_views=len(groups), prior_decision=old["timing"]["ingress/1/1/0"]["decision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    checks = independent_controls()
    print("paired-rounding independent controls", checks, flush=True)
    data = dict(protocol_sha256=sha256(protocol).hexdigest(), checks=checks, **replay(json.loads(protocol)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
