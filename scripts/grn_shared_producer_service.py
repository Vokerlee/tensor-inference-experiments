"""Charge the archived GRN/FC2 prefix route for producing its inputs on FC1."""

import argparse
from fractions import Fraction
from itertools import permutations, product
import json
from math import ceil
from pathlib import Path

from audit_grn_retention_service import (
    GRID, HEAD, HEAD_BYTES, K, MAX_COMPACT, PICKS, PIVOTS, RETURN,
    TAIL_BYTES, WIDE_PAIR, Service, choices, difference, dot, gram, partials,
    reciprocal_bounds, represented_norms, round_binary, rounded_word, source_data,
    square_limit, units,
)


ARENA = 56 * 1024
ISSUE = 8
LANES = 128
ROOTS = 2
WIDE_MODE = "fp32+fp32"
SOURCE_SCRATCH = 6 * HEAD
RESERVED = WIDE_PAIR + HEAD_BYTES + TAIL_BYTES + 2 * RETURN + SOURCE_SCRATCH + MAX_COMPACT
LIMITS = (0, 1, 2, 4, 8, 16, 63)


class ProducerReplay(Service):
    """Replace exogenous ingress with FC1, activation and norm-update service."""

    def __init__(self, packets, shared, switch, priorities, limit, window, roots, wide):
        super().__init__(packets, "project-prefix", ARENA - RESERVED,
                         0, ISSUE, LANES, roots, "reuse")
        self.shared = shared
        self.switch = switch
        self.priorities = priorities
        self.limit = limit
        self.window = window
        self.wide = wide
        self.last_source_tick = None
        self.first_attempt = None
        self.source = None
        self.source_end = None
        self.last_matrix = None
        self.arena_peak = 0
        self.first_full = None

    def source_width(self):
        return HEAD if self.seen < self.rows else K - HEAD

    def change_context(self, kind):
        if not self.shared:
            return 0
        cost = self.switch if self.last_matrix and self.last_matrix != kind else 0
        self.stats["context_switch_ticks"] += cost
        self.last_matrix = kind
        return cost

    def start_source(self, tick):
        if self.source or self.seen == 2 * self.rows or (self.shared and self.matrix):
            return
        width = self.source_width()
        tiles = width // 128
        if tiles not in (1, 2):
            raise ValueError("the archived FC1 split no longer has the assumed geometry")
        self.source = "matrix"
        self.source_end = tick + tiles * self.issue + self.change_context("producer")
        self.stats["producer_issues"] += tiles
        if self.shared:
            self.matrix = self.source_end, "producer", self.seen

    def source_gelu(self, tick):
        if self.source == "activation-ready" and self.vector is None:
            self.source = "activation"
            # One lane service unit is abstract. The charge covers activation
            # and a represented norm update for each of the produced channels.
            self.vector_start(tick, "producer-activation", self.seen, 4 * self.source_width())

    def finish_source(self, tick):
        phase, row = divmod(self.seen, self.rows)
        self.source = None
        self.source_end = None
        size = HEAD_BYTES if phase == 0 else TAIL_BYTES
        self.observe_arena()
        (self.head if phase == 0 else self.tail)[row] = size
        self.used += size
        self.stats["ingress_write_bytes"] += size
        self.seen += 1
        if self.seen == self.rows:
            self.head_ready = tick + ceil(HEAD / self.roots)
        if self.seen == 2 * self.rows:
            self.last_source_tick = tick
            self.group_ready = max(tick, self.head_ready) + ceil(16 / self.roots)
            self.scalar_ready = self.group_ready + ceil((K - HEAD) / self.roots) + 1

    def start_receiver(self, tick):
        available = self.prepared < self.limit
        if self.window == "tail" and self.pre is None:
            # At this boundary FC1 has no further issues. The available
            # interval and all three service lengths are already known.
            switch = self.switch if self.shared and self.last_matrix == "producer" else 0
            encode = 0 if self.wide else ceil(self.encoding_work(self.prepared) / self.lanes)
            attempt_ticks = ceil(HEAD / self.lanes) + 4 * self.issue + switch + encode
            available = (available and self.scalar_ready is not None
                         and tick + attempt_ticks <= self.scalar_ready
                         and self.vector is None and self.matrix is None)
        self.route = "project-prefix" if available or self.pre is not None else "raw"
        was_idle = self.matrix is None
        super().start(tick)
        if self.vector and self.vector[1] == "prepare" and self.first_attempt is None:
            self.first_attempt = tick
        if was_idle and self.matrix:
            stop, action, row = self.matrix
            self.matrix = stop + self.change_context("receiver"), action, row

    def finish_matrix(self, tick):
        _, action, row = self.matrix
        if not self.wide or action != "projection":
            super().finish_matrix(tick)
            return
        size, label = self.packets[row]
        if label == WIDE_MODE:
            self.used += size - self.head[row]
            self.head[row] = size
            self.mode[row] = label
            self.stats["encoded_rows"] += 1
        self.matrix = None
        self.prepared += 1
        self.pre = None
        self.pair_bytes = 0

    def observe_arena(self):
        pending = RETURN if self.matrix and self.matrix[1].startswith("final-") else 0
        live = self.used + self.normalize_bytes + self.pair_bytes + self.output_bytes + pending
        if self.source:
            live += 6 * self.source_width()
        self.arena_peak = max(live, self.arena_peak)
        if live > ARENA:
            raise ValueError("producer and receiver exceed the shared arena")

    def execute(self):
        for tick in range(1 + 128 * self.rows):
            self.tick = tick
            if self.output_bytes and self.merge is None and tick == self.link_end:
                self.output_bytes = 0
                self.done += 1
                self.stats["return_bytes"] += RETURN
                if self.first_full is None:
                    self.first_full = tick
                if self.done == self.rows:
                    break
            if self.matrix and self.matrix[0] == tick:
                if self.matrix[1] == "producer":
                    self.matrix = None
                else:
                    self.finish_matrix(tick)
            if self.source == "matrix" and self.source_end == tick:
                self.source = "activation-ready"
            if self.vector and self.vector[0] == tick:
                if self.vector[1] == "producer-activation":
                    self.finish_source(tick)
                    self.vector = None
                else:
                    self.finish_vector(tick)
            self.observe_arena()
            if self.priorities == "producer":
                self.start_source(tick)
                self.source_gelu(tick)
                self.start_receiver(tick)
            else:
                self.start_receiver(tick)
                self.start_source(tick)
                self.source_gelu(tick)
            self.observe_arena()
        else:
            raise ValueError("sampled cohort failed to drain")
        if self.seen != 2 * self.rows or self.used or self.source or self.feedback_count_error():
            raise ValueError("unfinished or imbalanced source and receiver")
        return dict(finish=tick, first_full=self.first_full, scalar_ready=self.scalar_ready,
                    head_ready=self.head_ready, last_source_tick=self.last_source_tick,
                    first_attempt=self.first_attempt, peak=self.arena_peak, **self.stats)

    def feedback_count_error(self):
        return (self.stats["producer_issues"] != 3 * self.rows
                or self.stats["return_bytes"] != RETURN * self.rows
                or self.stats["final_issues"] != 3 * self.rows - 2 * self.stats["encoded_rows"])


def exact_control(shared, root_ticks):
    """Enumerate two certifiable rows over the suffix, root and matrix cut."""
    outcomes = set()
    for chosen in product((False, True), repeat=2):
        tasks = [("final", row) for row in range(2)]
        tasks.extend(("early", row) for row in range(2) if chosen[row])
        if shared:
            tasks.extend(("suffix", row) for row in range(2))
        for order in permutations(tasks):
            suffix = {} if shared else {0: 1, 1: 2}
            early = set()
            returns = []
            tick = 0
            for action, row in order:
                if action == "suffix":
                    if row and 0 not in suffix:
                        break
                    tick += 1
                    suffix[row] = tick
                elif action == "early":
                    tick += 4
                    early.add(row)
                else:
                    if len(suffix) != 2 or (chosen[row] and row not in early):
                        break
                    tick = max(tick, max(suffix.values()) + root_ticks)
                    tick += 1 if chosen[row] else 3
                    returns.append(tick)
            else:
                outcomes.add((min(returns), max(returns), sum(chosen)))
    return sorted(outcomes)


def certified_wide(block):
    """Offline certificate for the unencoded FP32 pair on the same interval."""
    values, unit, weights, _, gamma, _, _ = source_data(block)
    norms, energy = represented_norms(values, unit)
    coeff = [units(rounded_word(gain * norm)) for gain, norm in zip(gamma, norms, strict=True)]
    bounds, _ = reciprocal_bounds(HEAD, unit, norms, energy)
    matrix_unit = unit / (GRID**2 * PIVOTS)
    results = []
    for i in PICKS:
        full = values[i*K:(i+1)*K]
        base, slope = partials(weights, coeff, full, range(HEAD))
        base = [v * GRID * PIVOTS for v in base]
        slope = [v * PIVOTS for v in slope]
        budget = Fraction(dot(base, base), 128**2)
        delta_base = difference([round_binary(v, matrix_unit, 24) for v in base], base)
        delta_slope = difference([round_binary(v, matrix_unit, 24) for v in slope], slope)
        passed = square_limit(gram(delta_base, delta_slope), bounds["prefix"], 0) <= budget
        results.append((WIDE_PAIR, WIDE_MODE) if passed else (HEAD_BYTES, "raw-bf16"))
    return results


def run():
    output = []
    numerical = []
    for block in range(3):
        packets, hashes, _ = choices(block)
        chosen = packets["project-prefix"]
        wide_choices = certified_wide(block)
        numerical.append(dict(block=block, hashes=hashes, rows=len(chosen),
                              wide_certified=sum(label == WIDE_MODE for _, label in wide_choices)))
        for shared, priorities, limit in product((False, True), ("producer", "receiver"), LIMITS):
            for switch in (0, ISSUE) if shared else (0,):
                for window in ("prefix", "tail"):
                    for roots in (ROOTS, 8) if window == "tail" else (ROOTS,):
                        result = ProducerReplay(chosen, shared, switch, priorities, limit,
                                                window, roots, False).execute()
                        output.append(dict(block=block, shared_matrix=shared, switch_ticks=switch,
                                           priority=priorities, attempt_budget=limit, window=window,
                                           roots_per_tick=roots, representation="compact", **result))
                        if window == "tail" and limit in (1, 2):
                            wide_result = ProducerReplay(wide_choices, shared, switch, priorities,
                                                         limit, window, roots, True).execute()
                            output.append(dict(block=block, shared_matrix=shared, switch_ticks=switch,
                                               priority=priorities, attempt_budget=limit, window=window,
                                               roots_per_tick=roots, representation="wide", **wide_result))
    controls = [dict(shared_matrix=shared, root_ticks=root, outcomes=exact_control(shared, root))
                for shared, root in product((False, True), (0, 4, 8))]
    return dict(status="complete", arena=ARENA, issue_ticks=ISSUE,
                vector_lane_terms_per_tick=LANES,
                numerical=numerical, cases=output, controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
