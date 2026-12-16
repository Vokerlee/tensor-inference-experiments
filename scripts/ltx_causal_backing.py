"""Replay a causal resident/backing allocation with charged panel transfers."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

from conv_panel_lifetime import PROTOCOL as PIPELINE_PROTOCOL, epochs
from learned_column_observer_inputs import ROOT
from ltx_causal_normalized_codes import (CAPTURE_PROTOCOL, LEVELS, combined, fit4, fixed_codes,
                                        loaded, moment, safe_suffix, visible)
from ltx_causal_normalized_codes import PROTOCOL as FORMAT_PROTOCOL
from ltx_lookahead_live_state import frontier, minimum_floor, round_floor


PROTOCOL = ROOT / "data/ltx-causal-backing-20261216/protocol.json"
POLICIES = ("exact", "immediate", "credit", "lookahead")


@dataclass(frozen=True)
class Record:
    size: int
    backing: bool
    finalized: bool


class Credit:
    def __init__(self, limit, backing_limit, token_bytes):
        self.limit = limit
        self.backing_limit = backing_limit
        self.token_bytes = token_bytes
        self.local = self.backing = self.peak_local = self.peak_backing = 0
        self.reads = self.writes = self.placed = 0
        self.read_tokens = self.write_tokens = 0
        self.finalized = self.peak_finalized = 0

    def transfer_tokens(self, size):
        return (size+self.token_bytes-1)//self.token_bytes

    def publish(self, size, finalized=True):
        backed = self.local+size > self.limit
        if backed:
            self.backing += size
            assert self.backing <= self.backing_limit
            self.peak_backing = max(self.peak_backing, self.backing)
            self.writes += size
            self.write_tokens += self.transfer_tokens(size)
            self.placed += 1
        else:
            self.local += size
            self.peak_local = max(self.peak_local, self.local)
        if finalized:
            self.finalized += size
            self.peak_finalized = max(self.peak_finalized, self.finalized)
        return Record(size, backed, finalized)

    def shrink(self, record, size):
        assert 0 < size <= record.size
        release = record.size-size
        if record.backing:
            self.backing -= release
            assert self.backing >= 0
        else:
            self.local -= release
            assert self.local >= 0
        self.finalized += -release if record.finalized else size
        self.peak_finalized = max(self.peak_finalized, self.finalized)
        return Record(size, record.backing, True)

    def consume(self, record):
        if record.backing:
            self.backing -= record.size
            self.reads += record.size
            self.read_tokens += self.transfer_tokens(record.size)
            assert self.backing >= 0
        else:
            self.local -= record.size
            assert self.local >= 0
        if record.finalized:
            self.finalized -= record.size
            assert self.finalized >= 0


@dataclass
class Pending:
    record: Record
    raw: bool
    moment_options: tuple
    thresholds: tuple
    menu: tuple


@dataclass
class Row:
    captured: int
    state: tuple
    records: list
    pending: Pending | None = None


def controls():
    cases = 0
    for limit, first, second, third in product(range(1, 8), range(1, 6), range(1, 6), range(1, 6)):
        bank = Credit(limit, 16, 3)
        a = bank.publish(first)
        b = bank.publish(second)
        assert bank.peak_local <= limit
        b = bank.shrink(b, 1)
        bank.consume(a)
        c = bank.publish(third)
        bank.consume(b)
        bank.consume(c)
        assert bank.local == bank.backing == bank.finalized == 0
        assert bank.reads == (a.size if a.backing else 0)+(b.size if b.backing else 0)+(c.size if c.backing else 0)
        assert bank.writes == (first if a.backing else 0)+(second if b.backing else 0)+(third if c.backing else 0)
        assert bank.read_tokens == sum((r.size+2)//3 for r in (a, b, c) if r.backing)
        cases += 1
    bank = Credit(3, 10, 3)
    alternatives = bank.publish(5, finalized=False)
    assert bank.finalized == 0
    chosen = bank.shrink(alternatives, 2)
    assert bank.backing == bank.finalized == 2
    bank.consume(chosen)
    assert bank.reads == 2 and bank.writes == 5
    assert bank.read_tokens == 1 and bank.write_tokens == 2
    assert bank.backing == bank.finalized == 0
    cases += 1
    return cases


def activation_panels():
    capture = json.loads(CAPTURE_PROTOCOL.read_bytes())
    codec = json.loads(FORMAT_PROTOCOL.read_bytes())
    size = capture["panel"]
    grid = capture["epsilon_denominator"]
    prepared = []
    for path, meta in capture["archives"].items():
        if meta["call"] != 0:
            continue
        for _, _, exact, x in loaded(meta, path, capture["grid_bits"]):
            panels = [x[j:j+size] for j in range(0, len(x), size)]
            table = tuple((moment(p, fit4(p, codec["int4_limit"], codec["scale_significand_bits"]), grid),
                           moment(p, fixed_codes(p, LEVELS[1], capture["grid_bits"]), grid),
                           moment(p, p, grid)) for p in panels)
            assert exact == 2  # Staged raw precision is priced separately.
            prepared.append(table)
    assert len(prepared) == 160
    return (prepared, capture["channels"] << (2*capture["grid_bits"]),
            2*capture["grid_bits"]+grid.bit_length()-1, (size//2+codec["fitted_scale_bytes"], size+1, 2*size))


def make_decisions(prepared, epsilon, exponent_bias):
    @lru_cache(maxsize=60000)
    def assess(index, panel, state, tolerance, delayed):
        options = tuple(combined(state, m) for m in prepared[index][panel])
        if not delayed:
            selected = next(i for i, candidate in enumerate(options)
                            if safe_suffix(candidate, epsilon, tolerance))
            return options, selected, ()
        thresholds = tuple(round_floor(minimum_floor(a, epsilon, tolerance), 8, exponent_bias) for a in options)
        return options, thresholds, frontier(thresholds)
    return assess


def outgoing_wave(state, bank, policy, assess, prepared, epsilon, widths, raw, reverse, ordinal,
                  tolerance, future, counters):
    panel = 7-ordinal if reverse else ordinal
    work = 0
    for row in state:
        original = prepared[row.captured][panel][-1]
        if row.pending:
            entry = row.pending
            code = next(j for j in entry.menu if entry.thresholds[j] <= original[0])
            row.state = entry.moment_options[code]
            assert safe_suffix(row.state, epsilon, tolerance, original[0])
            if entry.raw:
                # The outgoing panel has arrived. Read a pending raw row
                # into the reserved one-row workspace before recoding.
                bank.consume(entry.record)
                chosen = bank.publish(widths[code])
                work += 1
            else:
                chosen = bank.shrink(entry.record, widths[code])
            row.records.append(chosen)
            row.pending = None
        if ordinal == 7:
            final = combined(row.state, original)
            assert visible(final, epsilon, tolerance)
            for record in row.records:
                bank.consume(record)
            row.records.clear()
            counters["rows_verified"] += 1
            work += 8
            continue
        if policy == "exact" or (policy == "credit" and bank.local+future*widths[-1] <= bank.limit):
            row.state = combined(row.state, original)
            assert safe_suffix(row.state, epsilon, tolerance)
            row.records.append(bank.publish(widths[-1]))
            counters["exact_without_observation"] += 1
        elif policy == "lookahead":
            options, thresholds, menu = assess(row.captured, panel, row.state, tolerance, True)
            if len(menu) == 1:
                code = menu[0]
                row.state = options[code]
                row.records.append(bank.publish(widths[code]))
                work += 2
            else:
                size = sum(widths[j] for j in menu)
                raw_first = raw < size
                row.pending = Pending(bank.publish(raw if raw_first else size, finalized=False), raw_first, options,
                                      thresholds, menu)
                work += 2 if raw_first else 2+sum(j < len(widths)-1 for j in menu)
        else:
            options, code, _ = assess(row.captured, panel, row.state, tolerance, False)
            row.state = options[code]
            row.records.append(bank.publish(widths[code]))
            work += 2
        future -= 1
    return future, work


def receiver_epochs(cfg, pipe, case, stages, assessed, captures):
    mode, stripe, calls, raw, tolerance, policy = case
    prepared, epsilon, _, widths = captures
    rows = stripe*calls*12
    metadata = rows*(0 if policy == "exact" else (
        cfg["lookahead_metadata_bytes"] if policy == "lookahead" else cfg["immediate_metadata_bytes"]))
    stage_reserve = max(stage[4] for stage in stages)
    dedicated = cfg["workspace_bytes"]
    assert raw*128+sum(widths) <= dedicated
    capacity = pipe["result_bytes"]-stage_reserve-dedicated-metadata
    if capacity < 0:
        return None
    # Each row owns at most seven completed records and one pending
    # package. Formats and graph width provide an input-independent cap.
    pending_bound = max(sum(widths), raw*128) if policy == "lookahead" else 0
    backing_bound = rows*(7*widths[-1]+pending_bound)
    assert backing_bound <= cfg["backing_bytes"]
    profiles = []
    counters = Counter()
    result_peak = backing_peak = link_bytes = placed = traffic_floor = 0
    for reverse in (False, True):
        bank = Credit(capacity, cfg["backing_bytes"], pipe["token_bytes"])
        state = [Row(i % len(prepared), (0, 0, 0), []) for i in range(rows)]
        future = 7*rows
        trace = []
        for ordinal in range(8):
            cursor = 0
            for stage in stages:
                outgoing = stage[-1]
                read_before, write_before = bank.reads, bank.writes
                read_token_before, write_token_before = bank.read_tokens, bank.write_tokens
                if outgoing:
                    future, work = outgoing_wave(
                        state[cursor:cursor+outgoing], bank, policy, assessed, prepared, epsilon,
                        widths, raw*128, reverse, ordinal, tolerance, future, counters)
                    cursor += outgoing
                else:
                    work = 0
                trace.append((bank.reads-read_before, bank.writes-write_before, work,
                              bank.read_tokens-read_token_before, bank.write_tokens-write_token_before))
            assert cursor == rows
        assert bank.local == bank.backing == bank.finalized == future == 0
        assert all(not row.records and row.pending is None for row in state)
        stripe_floor = 2*max(0, bank.peak_finalized-capacity)
        assert bank.reads+bank.writes >= stripe_floor
        traffic_floor += stripe_floor
        result_peak = max(result_peak, stage_reserve+dedicated+metadata+bank.peak_local)
        backing_peak = max(backing_peak, bank.peak_backing)
        link_bytes += bank.reads+bank.writes
        placed += bank.placed
        profiles.append(trace)
    assert result_peak <= pipe["result_bytes"] and backing_peak <= backing_bound
    return profiles, dict(result_peak=result_peak, backing_peak=backing_peak, two_order_link_bytes=link_bytes,
                          two_order_link_lower=traffic_floor, two_order_backed_records=placed, **counters)


def elapsed(cfg, pipe, case, stages, profiles, cost):
    mode, stripe, _, _, _, _ = case
    basis = 27 if mode == "direct" else 48
    unit_weights = pipe["formats"]["int4_payload"]
    weight = basis*unit_weights
    generation = pipe["operations_per_mixed_panel"] if mode == "mix" else 0
    resident_w = (basis+(32 if mode == "mix" else 0))*unit_weights*pipe["token_bytes"]
    scratch = max(stage[3] for stage in stages)
    prefetch = 2*resident_w+scratch <= pipe["argument_bytes"]
    argument_peak = resident_w*(1+int(prefetch))+scratch
    if argument_peak > pipe["argument_bytes"]:
        return None
    now = weight+generation
    lower = now
    link_total = work_total = 0
    word = pipe["token_bytes"]
    for stripe_id in range(16//stripe):
        choices = iter(profiles[stripe_id % 2])
        for ordinal in range(8):
            fill = weight if ordinal < 7 else 0
            material = generation if ordinal < 7 else 0
            phase_fill, phase_material = fill, material
            overlapped = link_work = vector_work = 0
            for link, array, vector, _, _, outgoing in stages:
                read, write, actions, read_tokens, write_tokens = next(choices)
                # Producer writes are deferred to normalized delivery. Read
                # and write directions form distinct packed wave transfers.
                link -= 2*outgoing
                final = 16*outgoing if ordinal == 7 else 0
                packed_read = (read+word-1)//word
                packed_write = (write+word-1)//word
                assert packed_read <= read_tokens and packed_write <= write_tokens
                receiver_vector = cost*actions
                link_total += read+write
                work_total += actions
                producer = max(link, array, vector)
                # The witness finishes producer work, then executes each
                # dependent read, computation and write in row order.
                # Prefetch credit is available only in the producer window.
                if prefetch:
                    material -= min(producer-vector, material) if fill == 0 else 0
                    fill -= min(producer-link, fill)
                now += producer+read_tokens+receiver_vector+write_tokens+final
                serial_link = link+packed_read+packed_write+final
                serial_vector = vector+receiver_vector
                overlapped += max(serial_link, array, serial_vector)
                link_work += serial_link
                vector_work += serial_vector
            now += fill+material
            if prefetch:
                lower += max(overlapped, link_work+phase_fill, vector_work+phase_material)
            else:
                lower += overlapped+phase_fill+phase_material
        assert next(choices, None) is None
    assert lower <= now
    return dict(elapsed=now, elapsed_lower=lower, argument_peak=argument_peak,
                backing_link_bytes=link_total, vector_actions=work_total)


def run(cfg, pipe):
    captures = activation_panels()
    assessed = make_decisions(*captures[:3])
    results = []
    for case in product(cfg["modes"], cfg["stripes"], cfg["calls"], cfg["raw_scalar_bytes"],
                        cfg["tolerance_denominators"], POLICIES):
        mode, stripe, calls, raw, k, policy = case
        stages = list(epochs(mode, stripe*calls, cfg["cohort"]))
        receiver = receiver_epochs(cfg, pipe, case, stages, assessed, captures)
        if receiver is None:
            continue
        profiles, metrics = receiver
        assert metrics["rows_verified"] == 2*stripe*calls*12
        for cost in cfg["work_tokens"]:
            service = elapsed(cfg, pipe, case, stages, profiles, cost)
            if service:
                backing_lower = metrics["two_order_link_lower"]*(16//stripe//2)
                assert backing_lower <= service["backing_link_bytes"]
                results.append(dict(mode=mode, stripe=stripe, calls=calls, raw=raw, tolerance=k,
                                    policy=policy, work=cost, backing_link_lower=backing_lower,
                                    **metrics, **service))
    return dict(controls=controls(), cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    pipe = json.loads(PIPELINE_PROTOCOL.read_bytes())
    result = run(cfg, pipe)
    target.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    (target/"cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    stats = Counter()
    for case in result["cases"]:
        policy = case["policy"]
        stats[f"{policy}/cases"] += 1
        stats[f"{policy}/with_backing"] += case["backing_link_bytes"] > 0
    print(json.dumps(dict(**stats, controls=result["controls"], cases=len(result["cases"])), sort_keys=True))


if __name__ == "__main__":
    main()
