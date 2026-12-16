"""A causal scale-bank observer with priced 32-value word projections."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from banked_compact_observer import while_live
from conv_budgeted_issues import UNIT, blocks, minimum_header, round_group
from conv_finite_format import PRODUCT_UNIT
from observer_staging_cost import weight_values
from ordered_buffer_flow import raw_lifetimes
from receiver_certificate_frontier import Interval, envelope, prefix_certificate
from service_duration_frontier import witness_inputs
from source_reuse_observer import (
    WORD, ceil_div, common_schedule, fixed_observer, memory, packet_words, read_archive, use_groups,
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


def dispatch(jobs, units, born, scratch_rate, merge_limit):
    """Price a finite same-source reduction fan-in and per-cycle scratch reads."""
    waiting, starts, index = [], [], 0
    tick = jobs[0].release if jobs else 0
    while index < len(jobs) or waiting:
        while index < len(jobs) and jobs[index].release <= tick:
            waiting.append(jobs[index])
            index += 1
        if not waiting:
            tick = jobs[index].release
            continue
        written, cached = Counter(), set()
        rest = []
        served = 0
        for job in waiting:
            target = (job.source, job.level)
            reread = born[job.word] < tick
            needs_slot = reread and job.word not in cached
            can_send = served < units and written[target] < merge_limit and (not needs_slot or len(cached) < scratch_rate)
            if not can_send:
                rest.append(job)
                continue
            starts.append((tick, job))
            written[target] += 1
            served += 1
            if reread:
                cached.add(job.word)
        waiting = rest
        tick += 1
    assert len(starts) == len(jobs)
    fan_in = Counter((tick, job.source, job.level) for tick, job in starts)
    delivered = Counter(tick for tick, _ in starts)
    read = Counter(tick for tick, _ in {(tick, job.word) for tick, job in starts if tick > born[job.word]})
    assert all(tick >= job.release for tick, job in starts)
    assert max(delivered.values(), default=0) <= units
    assert max(fan_in.values(), default=0) <= merge_limit
    assert max(read.values(), default=0) <= scratch_rate
    return starts, max(fan_in.values(), default=0), sum(count - 1 for count in fan_in.values())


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


def add_vector(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def cohort_tiles(tile, rows, offsets, cache, filters, outputs, exponent, count):
    """Keep a shared reference interval and one residual interval per cohort."""
    unit = 1 << (exponent - PRODUCT_UNIT)
    limit = (1 << 31) - 1
    common = [[0] * 3 for _ in range(4 * outputs)]
    cohorts = [[[0] * 3 for _ in range(4 * outputs)] for _ in range(count)]
    for i, ((_, kernel, _), source, level) in enumerate(zip(
            blocks(tile, filters, outputs, "im2col"), rows, offsets, strict=True)):
        moments = cache[source][0][0]
        for out, w in enumerate(kernel):
            low, high = min(w), max(w)
            wmax = max(abs(low), abs(high))
            source_bound = envelope(moments[:2], low, high)
            idx = out * 4 + i // 9
            common[idx] = add_vector(common[idx], (source_bound.lo // unit, ceil_div(source_bound.hi, unit),
                                                  ceil_div(wmax * moments[1], unit)))
            if level is not None:
                error = envelope(moments[2:], low, high)
                cohorts[level][idx] = add_vector(cohorts[level][idx], (error.lo // unit, ceil_div(error.hi, unit),
                                                                     ceil_div(wmax * moments[3], unit)))
    cumulative = [[0] * 3 for _ in common]
    result = []
    for cohort in cohorts:
        cumulative = [add_vector(a, b) for a, b in zip(cumulative, cohort, strict=True)]
        values = []
        all_fit = True
        for (lo, hi, magnitude), (minus, plus, extra) in zip(common, cumulative, strict=True):
            radius = ceil_div(36 * (magnitude + extra), 1 << 24) + 1
            if max(abs(lo), abs(hi), magnitude + extra, abs(minus - radius), abs(plus + radius)) > limit:
                all_fit = False
                break
            values.append((Interval(lo * unit, hi * unit), Interval((minus - radius) * unit, (plus + radius) * unit)))
        result.append(tuple(values) if all_fit else None)
    if any(max(map(abs, values)) > limit for cohort in cohorts for values in cohort):
        return [None] * count
    return result


def cohort_quality(capture, rows, offsets, cache, exponent, family, outputs, cuts, width):
    per_tile = len(rows) // 2
    filters = weight_values(256, outputs, family)
    empty = [False] * per_tile
    first_ref, first = tile_values("im2col", capture[0], empty, filters, outputs, [WIDE])
    # First tile always takes the already scheduled wide path.
    left = cohort_tiles(capture[0], rows[:per_tile], [None] * per_tile, cache, filters, outputs, exponent, 1)[0]
    right = cohort_tiles(capture[1], rows[per_tile:], offsets[per_tile:], cache, filters, outputs, exponent, width)
    result = {}
    for maximum, candidate in enumerate(right):
        selected = [k is not None and k <= maximum for k in offsets[per_tile:]]
        second_ref, second = tile_values("im2col", capture[1], selected, filters, outputs, ["int8"])
        reference = (first_ref, second_ref)
        bias = max(abs(value) for values in reference for value in values) // 2
        truth = outputs_at_cuts(reference, (first[WIDE], second["int8"]), bias)
        if left is None or candidate is None:
            result[maximum] = dict(status="overflow", truth=truth)
            continue
        proof = {cut: prefix_certificate(left, first[WIDE], candidate, bias, cut) for cut in cuts}
        for cut, bound in proof.items():
            assert bound["bound"] >= truth[cut]["error"] and bound["amplitude"] <= truth[cut]["amplitude"]
        result[maximum] = dict(status="bounded", proof=proof, truth=truth)
    return result


def offsets_for(rows, case, births, per_tile, gate, support):
    return [support[row]["offset"] if i >= per_tile and admit and when - 1 >= gate and support[row]["supported"] else None
            for i, (row, (_, _, admit), when) in enumerate(zip(rows, case["compact"]["issued"], births, strict=True))]


def cohort_trials(profile, rows, raw, case, bank, staging, phase_by_charge, gate, support, intervals, decision, config,
                  capture, tiles, outputs, families, cuts, width, cfg, schedule_cache, numerical_cache):
    """Offer nested masks to the same guard, with shared coefficient state."""
    extra_state = max(0, (3 + 3 * width) * 2 * outputs * 4 * 4 + 128 - cfg["certificate_state_bytes"])
    results = []
    ready = decision + width - 1
    if ready > gate:
        return [dict(config, policy="cohort", observer_ready=ready, status="observer_deadline")]
    ordinary = phase_by_charge["0"]["wide+wide"]
    offsets = offsets_for(rows, case, ordinary["births"], profile["per_tile"], gate, support)
    if not any(k is not None for k in offsets):
        return [dict(config, policy="cohort", observer_ready=ready, status="no_suffix")]
    state_start, _, state_bytes = intervals[-1]
    interval_with_state = [*intervals[:-1], (state_start, ready, state_bytes + extra_state)]
    quality_key = capture, tuple(offsets), width
    if quality_key not in numerical_cache:
        numerical_cache[quality_key] = {family: cohort_quality(tiles, rows, offsets, cfg["moments"], cfg["certificate_exponent"],
                                                               family, outputs, cuts, width)
                                        for family in families}
    proofs = numerical_cache[quality_key]
    for maximum, charge in product(range(width), map(int, phase_by_charge)):
        levels = {source: dict(row, supported=row["supported"] and row["offset"] <= maximum)
                  for source, row in support.items()}
        candidate = dict(config, policy="cohort", observer_ready=ready, charge=charge, max_growth=maximum,
                         certificate_state_bytes=cfg["certificate_state_bytes"] + extra_state)
        wide = phase_by_charge[str(charge)]["wide+wide"]
        key = ((gate, tuple(levels[row]["supported"] for row in rows)), charge)
        if key not in schedule_cache:
            schedule_cache[key] = switched_schedule(profile, case, rows, bank, staging, wide, charge, gate, levels)
        candidate.update(fit(profile, rows, raw, wide, schedule_cache[key], gate,
                             interval_with_state, cfg["capacity_bytes"]))
        if candidate["status"] == "fit":
            actual = tuple(i for i, off in enumerate(offsets) if off is not None and off <= maximum)
            assert tuple(candidate["selected"]) == actual
            candidate["metrics"] = {family: proof[maximum] for family, proof in proofs.items()}
        results.append(candidate)
    return results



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
    cohort_cache = {}
    for capture, (tiles, outputs) in cases.items():
        data = input_words(rows, tiles)
        trials = []
        phase = reference["calendar"]["im2col"]["0"]["wide+wide"]
        anchor = phase["matrix_ends"][0] + 12
        variants = [("scalar", k) for k in cfg["scale_candidates"]]
        variants += [("paired", k) for k in cfg["scale_candidates"] if k > 1]
        for (engine, width), units, gate, placement in product(variants, cfg["word_projection_units"],
                                                               cfg["decision_ticks"], cfg["ingress_placements"]):
            if gate < anchor:
                continue
            requested = {row for i, (row, (_, _, admit), born) in enumerate(
                zip(rows, case["compact"]["issued"], phase["births"], strict=True)
            ) if i >= per_tile and admit and born - latency >= gate}
            jobs, openings, bases = create_jobs(groups, raw, data, requested, width, engine == "paired")
            bypass = placement == "pipeline"
            delivery = {word: tick + int(bypass) for word, tick in raw.items()}
            pipeline = [(tick, delivery[word], WORD) for word, tick in raw.items()] if bypass else []
            jobs = [replace(j, release=max(j.release, delivery[j.word])) for j in jobs]
            jobs.sort(key=lambda job: (job.release, job.word, job.level))
            starts, fan_in, merges = dispatch(jobs, units, delivery, cfg["scratch_words_per_tick"],
                                              cfg["parallel_same_source"] if bypass else 1)
            table, support, completed, _ = records(groups, data, delivery, openings, bases, starts, requested, width,
                                                   cfg["moment_fraction_bits"])
            omitted = len(requested) - sum(support[key]["supported"] for key in requested)
            for updates in cfg["source_updates_per_tick"]:
                last = fanout_times(groups, completed, updates)
                decision = max(last.values()) + 1
                intervals, traffic = occupation(groups, starts, delivery, openings, completed, last, requested, width, cfg)
                intervals = [*intervals[:-1], *pipeline, intervals[-1]]
                config = dict(engine=engine, width=width, units=units, updates=updates, gate=gate,
                              observer_ready=decision, requested=len(requested), unsupported=omitted,
                              word_jobs=len(jobs), projections=sum(j.scales for j in jobs), traffic=traffic,
                              placement=placement, max_fan_in=fan_in, parallel_merges=merges)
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
                if width > 1 and valid and traffic["fragment_write_port"] <= cfg["scratch_words_per_tick"]:
                    trial_config = dict(cfg, moments=table)
                    trials.extend(cohort_trials(profile, rows, raw, case, bank, staging, reference["calendar"]["im2col"],
                                               gate, support, intervals, decision, config, capture, tiles, outputs,
                                               [*branch["families"], *staging["extra_weights"]], receiver["readouts"],
                                               width, trial_config, schedules, cohort_cache))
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
