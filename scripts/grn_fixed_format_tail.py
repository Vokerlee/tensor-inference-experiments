"""Price fixed-format certificates and a late GRN tail oracle on the paid producer."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_grn_retention_service import COMPONENTS, LIMIT, projection_choice
from grn_shared_producer_service import (
    ARENA, GRID, HEAD, HEAD_BYTES, ISSUE, K, PICKS, PIVOTS, RETURN, WIDE_MODE,
    WIDE_PAIR, ProducerReplay, certified_wide, dot, partials, reciprocal_bounds, represented_norms,
    rounded_word, source_data, units,
)


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-grn-shared-producer/result.json"
FORMATS = ("wide", *("+".join(pair) for pair in COMPONENTS))
RAW = (HEAD_BYTES, "raw-bf16")
CAPS = (49_408, 49_664, 50_176, ARENA)
ATTEMPTS = 2


class SharedArenaOverflow(ValueError):
    pass


class FixedFormatReplay(ProducerReplay):
    def __init__(self, packets, plan, switch, roots, capacity):
        super().__init__(packets, True, switch, "producer", len(plan), "tail", roots, False)
        self.plan = plan
        self.capacity = capacity
        self.completed_formats = []

    def start_receiver(self, tick):
        row = self.pre[0] if self.pre else self.prepared
        self.wide = row < len(self.plan) and self.plan[row] == "wide"
        super().start_receiver(tick)

    def encoding_work(self, row):
        if row >= len(self.plan) or self.plan[row] == "all":
            return super().encoding_work(row)
        # One tested option still pays the same fixed setup and one
        # certificate evaluation. A rejection retains the raw source.
        return 128 + 5 * 128

    def finish_vector(self, tick):
        if self.vector[1] == "encode":
            self.completed_formats.append(self.packets[self.vector[2]][1])
        super().finish_vector(tick)

    def finish_matrix(self, tick):
        _, action, row = self.matrix
        if action == "projection":
            self.wide = self.plan[row] == "wide"
            if self.wide:
                self.completed_formats.append(self.packets[row][1])
        super().finish_matrix(tick)

    def observe_arena(self):
        super().observe_arena()
        if self.arena_peak > self.capacity:
            raise SharedArenaOverflow(f"observed peak {self.arena_peak}")


def numerical(block):
    values, unit, weights, _, gamma, _, hashes = source_data(block)
    norms, energy = represented_norms(values, unit)
    coefficients = [units(rounded_word(gain * norm)) for gain, norm in zip(gamma, norms, strict=True)]
    bounds, _ = reciprocal_bounds(HEAD, unit, norms, energy)
    matrix_unit = unit / (GRID**2 * PIVOTS)
    wide = certified_wide(block)
    assert all(packet == (WIDE_PAIR, WIDE_MODE) for packet in wide)
    records = []
    for row in PICKS[:ATTEMPTS]:
        original = values[row*K:(row+1)*K]
        base, slope = partials(weights, coefficients, original, range(HEAD))
        base = [v * GRID * PIVOTS for v in base]
        slope = [v * PIVOTS for v in slope]
        limit = Fraction(dot(base, base), LIMIT**2)
        choices = {"all": projection_choice(base, slope, matrix_unit, bounds["prefix"], limit),
                   "wide": (WIDE_PAIR, WIDE_MODE)}
        for pair in COMPONENTS:
            choices["+".join(pair)] = projection_choice(
                base, slope, matrix_unit, bounds["prefix"], limit, components=(pair,))
        accepted = [packet for label, packet in choices.items()
                    if label not in ("wide", "all") and packet != RAW]
        assert choices["all"] == min(accepted, key=lambda packet: packet[0], default=RAW)
        records.append(dict(row=row, choices=choices))
    return records, hashes


def simulate(records, plan, static, switch, roots, capacity):
    packets = [row["choices"][form] for row, form in zip(records, plan)]
    packets.extend([RAW] * (len(PICKS) - len(plan)))
    replay = FixedFormatReplay(packets, plan, switch, roots, capacity)
    try:
        outcome = replay.execute()
    except SharedArenaOverflow:
        return dict(plan=plan, static=static, peak=replay.arena_peak, feasible=False)
    return dict(plan=plan, static=static, committed=replay.completed_formats, feasible=True, **outcome)


def cases(block, archive):
    records, hashes = numerical(block)
    assert hashes == archive["numerical"][block]["hashes"]
    output = []
    uniform = [tuple([kind] * count) for kind in (*FORMATS, "all") for count in (1, 2)]
    mixed = [plan for plan in product(FORMATS, repeat=2) if plan[0] != plan[1]]
    for switch, roots, cap in product((0, ISSUE), (2, 8), CAPS):
        raw = simulate(records, (), True, switch, roots, cap)
        assert raw["feasible"]
        matched = [row for row in archive["cases"] if row["block"] == block and row["shared_matrix"]
                   and row["priority"] == "producer" and row["window"] == "tail"
                   and row["switch_ticks"] == switch and row["roots_per_tick"] == roots]
        assert raw["finish"] == next(row["finish"] for row in matched if row["attempt_budget"] == 0)
        rows = [raw]
        for plan in uniform + mixed:
            result = simulate(records, plan, plan in uniform, switch, roots, cap)
            if cap == ARENA and plan in uniform and plan[0] in ("all", "wide"):
                control = next(row for row in matched if row["attempt_budget"] == len(plan)
                               and row["representation"] == ("wide" if plan[0] == "wide" else "compact"))
                assert all(result[key] == control[key] for key in
                           ("finish", "first_full", "peak", "scalar_ready", "encoded_rows")
                           if key in control)
            rows.append(result)
        valid = [row for row in rows if row["feasible"]]
        key = lambda row: (row["finish"], row["first_full"], row["peak"], len(row["plan"]))
        static = min((row for row in valid if row["static"]), key=key)
        oracle = min(valid, key=key)
        assert oracle["finish"] <= static["finish"]
        output.append(dict(switch=switch, roots=roots, cap=cap, static=static, oracle=oracle, rows=rows))
        print(block, switch, roots, cap, raw["finish"], static["finish"], static["plan"],
              oracle["finish"], oracle["plan"], flush=True)
    return dict(block=block, records=records, profiles=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PARENT.read_bytes()
    result = cases(args.block, json.loads(prior))
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(), **result),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
