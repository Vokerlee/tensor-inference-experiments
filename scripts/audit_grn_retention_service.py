"""Replay finite live-state and paid work for a GRN/FC2 prefix."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from itertools import product
import json
from math import ceil
from pathlib import Path

from archived_grn_fc2_credit import GRID, K, units
from audit_grn_joint_projection_state import dot, narrow_integer, partials, represented_norms, round_binary
from audit_grn_reciprocal_retention import (
    PICKS, PIVOTS, difference, gram, quantize, reciprocal_bounds, square_limit, storage,
)
from grn_signed_statistic_update import source_data
from partial_gram_contrast import nearest_integer, rounded_word


HEAD = 256
HEAD_BYTES = 2 * HEAD
TAIL_BYTES = 2 * (K - HEAD)
RETURN = 512
WIDE_PAIR = 2 * RETURN
LIMIT = 128
PROBES = 4
CAPS = (32_768, 36_864, 40_960, 49_152, 65_536)
ROUTES = ("raw", "raw-probe", "project-prefix", "project-group")
COMPONENTS = (("int8", "int8"), ("int8", "int4"), ("bf16", "int8"),
              ("bf16", "int6"), ("bf16", "int4"), ("bf16", "zero"))
MAX_COMPACT = max(storage(a, 128)+storage(b, 128) for a, b in COMPONENTS)


def spectral_upper(matrix):
    """Gershgorin upper bound on the positive semidefinite W W^T."""
    return max(sum(abs(dot(row, other)) for other in matrix) for row in matrix)


def projection_choice(base, slope, unit, interval, budget, components=COMPONENTS):
    pivot = nearest_integer(sum(interval)*PIVOTS / 2)
    center = F(pivot, PIVOTS)
    rounded_base = [round_binary(value, unit, 24) for value in base]
    rounded_slope = [round_binary(value, unit, 24) for value in slope]
    # Quantize the pivoted result after its two rounded incoming vectors.
    # Round this intermediate onto the common lattice as well.
    reference = [u + v*pivot//PIVOTS for u, v in zip(base, slope, strict=True)]
    candidate = [u + nearest_integer(F(v*pivot, PIVOTS)) for u, v in zip(rounded_base, rounded_slope, strict=True)]
    output = HEAD_BYTES, "raw-bf16"
    for intercept, gradient in components:
        width = storage(intercept, 128) + storage(gradient, 128)
        if width >= output[0]:
            continue
        first = difference(quantize(intercept, candidate, unit), reference)
        second = difference(quantize(gradient, rounded_slope, unit), slope)
        if square_limit(gram(first, second), interval, center) <= budget:
            output = width, f"{intercept}+{gradient}"
    return output


def raw_choice(row, head_weights, coefficients, weight_bound, interval, full_budget):
    """Use four cheap weight probes for a sufficient lower reference."""
    probe_norm = sum(dot(w, row)**2 for w in head_weights[:PROBES])
    probe_budget = F(probe_norm, LIMIT**2)
    assert probe_budget <= full_budget
    for bits in (4, 8):
        diff = difference(narrow_integer(row, bits), row)
        scaled = [F(value, GRID)*d for value, d in zip(diff, coefficients, strict=True)]
        if weight_bound*square_limit(gram(diff, scaled), interval, 0) <= probe_budget:
            projected = [dot(w, diff) for w in head_weights]
            correction = [dot(w, scaled) for w in head_weights]
            assert square_limit(gram(projected, correction), interval, 0) <= full_budget
            return storage(f"int{bits}", HEAD), f"raw-int{bits}"
    return HEAD_BYTES, "raw-bf16"


def residual_from_two_vectors(target, first, second):
    """Best possible squared residual over two free real coefficients."""
    aa, ab, bb = gram(first, second)
    left, right = dot(target, first), dot(target, second)
    energy = dot(target, target)
    determinant = aa*bb - ab*ab
    if determinant:
        retained = F(bb*left*left - 2*ab*left*right + aa*right*right, determinant)
    elif aa:
        retained = F(left*left, aa)
    elif bb:
        retained = F(right*right, bb)
    else:
        retained = F(0)
    assert 0 <= retained <= energy
    return energy - retained


def original_tile_oracle(weights, coefficient, row, base, slope, interval, actual, tally):
    # Give the tested one-pass arrangement two freely chosen, per-row
    # real coefficients. This is a lower bound before retaining/rounding
    # either of the original unweighted K128 partials.
    budget = F(dot(base, base), LIMIT**2)
    grouped = tuple(sorted(range(HEAD), key=coefficient.__getitem__))[:128]
    for label, chosen in (("native", range(128)), ("sorted-gain", grouped)):
        first, _ = partials(weights, coefficient, row, chosen)
        residual = residual_from_two_vectors(slope, first, difference(base, first))
        tally[label]["rows"] += 1
        tally[label]["fits_live_interval"] += residual * (interval[1]/GRID)**2 <= budget
        tally[label]["fits_realized_denominator"] += residual * (actual/GRID)**2 <= budget


def choices(block):
    values, unit, weights, _, gamma, _, hashes = source_data(block)
    norms, energy = represented_norms(values, unit)
    coeff = [units(rounded_word(gain*norm)) for gain, norm in zip(gamma, norms, strict=True)]
    bounds, actual = reciprocal_bounds(HEAD, unit, norms, energy)
    head_weights = [row[:HEAD] for row in weights]
    weight_bound = spectral_upper(head_weights)
    matrix_unit = unit / (GRID**2 * PIVOTS)
    cases = {route: [] for route in ROUTES}
    oracle = {label: Counter() for label in ("native", "sorted-gain")}
    for i in PICKS:
        full = values[i*K:(i+1)*K]
        row = full[:HEAD]
        base, slope = partials(weights, coeff, full, range(HEAD))
        original_tile_oracle(weights, coeff, full, base, slope, bounds["prefix"], actual, oracle)
        raw_budget = F(dot(base, base), LIMIT**2)
        raw = raw_choice(row, head_weights, coeff[:HEAD], weight_bound, bounds["prefix"], raw_budget)
        base = [v * GRID * PIVOTS for v in base]
        slope = [v * PIVOTS for v in slope]
        budget = F(dot(base, base), LIMIT**2)
        cases["raw"].append((HEAD_BYTES, "raw-bf16"))
        cases["raw-probe"].append(raw)
        for route, key in (("project-prefix", "prefix"), ("project-group", "group32")):
            cases[route].append(projection_choice(base, slope, matrix_unit, bounds[key], budget))
    return cases, hashes, oracle


class Service:
    """One matrix, one vector, one input stream, and finite row staging."""

    def __init__(self, packets, route, cap, gap, issue, lanes, roots, replace):
        self.packets = packets
        self.rows = len(packets)
        self.route = route
        self.cap = cap
        self.gap = gap
        self.issue = issue
        self.lanes = lanes
        self.roots = roots
        self.replace = replace
        self.seen = self.used = self.prepared = self.done = 0
        self.head = [0] * self.rows
        self.tail = [0] * self.rows
        self.mode = ["raw-bf16"] * self.rows
        self.peak_pool = self.peak_live = 0
        self.input_ready = 0
        self.head_ready = self.group_ready = self.scalar_ready = None
        self.vector = self.matrix = None
        self.pre = self.ready = None
        self.merge = None
        self.normalize_bytes = self.pair_bytes = self.output_bytes = 0
        self.link_end = 0
        self.stats = Counter()

    def observe_peak(self):
        self.peak_pool = max(self.peak_pool, self.used)
        self.peak_live = max(self.peak_live, self.used + self.pair_bytes + self.normalize_bytes + self.output_bytes)
        assert self.used <= self.cap

    def finish_vector(self, tick):
        _, action, row = self.vector
        self.vector = None
        if action == "prepare":
            self.pre = (row, "matrix")
        elif action == "normal":
            self.ready = row
        elif action == "merge":
            self.normalize_bytes = 0
            self.merge = None
            self.link_end = tick + 4
        else:
            size, state = self.packets[row]
            if self.replace != "reuse" and size < self.head[row]:
                self.peak_pool = max(self.peak_pool, self.used + size)
                self.peak_live = max(self.peak_live, self.used + size + self.pair_bytes +
                                     self.normalize_bytes + self.output_bytes)
            self.used += size - self.head[row]
            self.head[row] = size
            self.mode[row] = state
            self.prepared += 1
            self.pre = None
            self.pair_bytes = 0
            self.stats["encoded_rows"] += state != "raw-bf16"
            self.stats["raw_after_probe"] += state == "raw-bf16"

    def finish_matrix(self, tick):
        _, action, row = self.matrix
        self.matrix = None
        if action == "projection":
            self.pre = (row, "encode")
        else:
            assert not self.output_bytes
            self.output_bytes = RETURN
            if action == "final-compact":
                self.merge = row
                self.link_end = 0
            else:
                self.normalize_bytes = 0
                self.link_end = tick + 4

    def ingress(self, tick):
        if self.seen == 2*self.rows or tick < self.input_ready:
            return
        phase, row = divmod(self.seen, self.rows)
        size = HEAD_BYTES if phase == 0 else TAIL_BYTES
        # A copy already started has reserved its destination in this pool.
        extra = max(self.copy_bytes(), self.reserved_copy(tick))
        # Protect the slot as soon as the last prefix row is admitted.
        if self.replace == "reserved-copy" and self.seen + 1 == self.rows:
            extra = max(extra, MAX_COMPACT)
        if self.used + size + extra > self.cap:
            return
        (self.head if phase == 0 else self.tail)[row] = size
        self.used += size
        self.stats["ingress_write_bytes"] += size
        self.seen += 1
        self.input_ready = tick + self.gap
        if self.seen == self.rows:
            self.head_ready = tick + ceil(HEAD / self.roots)
        if self.seen == 2*self.rows:
            start = max(tick, self.head_ready)
            self.group_ready = start + ceil(16 / self.roots)
            self.scalar_ready = self.group_ready + ceil((K-HEAD) / self.roots) + 1

    def copy_bytes(self):
        if self.replace != "reuse" and self.vector and self.vector[1] == "encode":
            size = self.packets[self.vector[2]][0]
            if size < HEAD_BYTES:
                return size
        return 0

    def reserved_copy(self, tick):
        if self.replace != "reserved-copy" or self.seen < self.rows or self.prepared == self.rows:
            return 0
        if self.scalar_ready is not None and tick >= self.scalar_ready and self.pre is None:
            return 0
        return MAX_COMPACT

    def vector_start(self, tick, action, row, work):
        duration = ceil(work / self.lanes)
        self.vector = tick + duration, action, row
        self.stats["vector_ticks"] += duration

    def encoding_work(self, row):
        return 128 + len(COMPONENTS) * 5 * 128

    def start(self, tick):
        scalar = self.scalar_ready is not None and tick >= self.scalar_ready
        if self.matrix is None:
            if self.ready is not None:
                row = self.ready
                compact = "+" in self.mode[row]
                tiles = 1 if compact else 3
                duration = tiles*self.issue
                if self.merge is None and tick + duration >= self.link_end:
                    self.matrix = tick + duration, "final-compact" if compact else "final-raw", row
                    self.stats["matrix_issues"] += tiles
                    self.stats["final_issues"] += tiles
                    self.stats["state_read_bytes"] += self.head[row] + self.tail[row]
                    self.used -= self.head[row] + self.tail[row]
                    self.head[row] = self.tail[row] = 0
                    self.ready = None
            elif self.pre and self.pre[1] == "matrix":
                row, _ = self.pre
                self.matrix = tick + 4*self.issue, "projection", row
                self.pre = (row, "projecting")
                self.stats["matrix_issues"] += 4
                self.stats["pre_issues"] += 4
                self.stats["projection_read_bytes"] += 2*HEAD_BYTES
                self.stats["wide_pair_write_bytes"] += WIDE_PAIR
        if self.vector is not None:
            return
        if self.merge is not None:
            self.vector_start(tick, "merge", self.merge, 128)
            return
        if self.pre and self.pre[1] == "encode":
            row, _ = self.pre
            size = self.packets[row][0]
            extra = size if self.replace != "reuse" and size < HEAD_BYTES else 0
            if self.used + extra <= self.cap:
                # Enumerating each format requires two residual energies
                # and the cross product, plus intercept formation.
                self.vector_start(tick, "encode", row, self.encoding_work(row))
                self.stats["wide_pair_read_bytes"] += WIDE_PAIR
                self.stats["state_write_bytes"] += extra or (size if size < HEAD_BYTES else 0)
                return
            if not scalar:
                return
            # A full pool after the denominator is ready can use the
            # original raw row without committing the projected record.
            self.prepared += 1
            self.pre = None
            self.pair_bytes = 0
            self.stats["cancel_copy"] += 1
        if scalar and self.normalize_bytes == 0:
            row = self.stats["normalized_rows"]
            if row < self.rows and (not self.pre or self.pre[0] != row):
                compact = "+" in self.mode[row]
                work = (K-HEAD + 128) if compact else K
                self.normalize_bytes = TAIL_BYTES + RETURN if compact else HEAD_BYTES + TAIL_BYTES
                self.vector_start(tick, "normal", row, work)
                self.stats["normalized_rows"] += 1
                return
        ready = self.group_ready if self.route == "project-group" else self.head_ready
        if scalar or self.pre is not None or self.route == "raw" or ready is None or tick < ready:
            return
        row = self.prepared
        if row == self.rows:
            return
        if self.route == "raw-probe":
            size = self.packets[row][0]
            extra = size if self.replace != "reuse" and size < HEAD_BYTES else 0
            if self.used + extra <= self.cap:
                self.vector_start(tick, "encode", row, (PROBES + 2*4)*HEAD)
                self.stats["probe_source_read_bytes"] += HEAD_BYTES
                self.stats["state_write_bytes"] += size if size < HEAD_BYTES else 0
        else:
            self.pair_bytes = WIDE_PAIR
            self.pre = (row, "preparing")
            self.vector_start(tick, "prepare", row, HEAD)
            self.stats["projection_attempts"] += 1

    def run(self):
        tick = 0
        while self.done < self.rows:
            if self.output_bytes and self.merge is None and tick == self.link_end:
                self.output_bytes = 0
                self.done += 1
                self.stats["return_bytes"] += RETURN
            if self.matrix and self.matrix[0] == tick:
                self.finish_matrix(tick)
            if self.vector and self.vector[0] == tick:
                self.finish_vector(tick)
            self.ingress(tick)
            self.observe_peak()
            extra = max(self.copy_bytes(), self.reserved_copy(tick))
            self.peak_pool = max(self.peak_pool, self.used + extra)
            self.peak_live = max(self.peak_live, self.used + extra + self.pair_bytes +
                                 self.normalize_bytes + self.output_bytes)
            self.start(tick)
            extra = max(self.copy_bytes(), self.reserved_copy(tick))
            self.peak_pool = max(self.peak_pool, self.used + extra)
            self.peak_live = max(self.peak_live, self.used + extra + self.pair_bytes +
                                 self.normalize_bytes + self.output_bytes)
            self.observe_peak()
            if self.done == self.rows:
                assert self.used == self.normalize_bytes == self.pair_bytes == 0
                break
            events = [self.input_ready, self.head_ready, self.group_ready, self.scalar_ready, self.link_end]
            for resource in (self.vector, self.matrix):
                if resource:
                    events.append(resource[0])
            if self.ready is not None and self.matrix is None:
                tiles = 1 if "+" in self.mode[self.ready] else 3
                events.append(self.link_end - tiles*self.issue)
            future = [event for event in events if event is not None and event > tick]
            if not future:
                break
            tick = min(future)
        assert self.peak_pool <= self.cap
        return dict(done=self.done, seen=self.seen, finish=tick if self.done == self.rows else None,
                    peak_pool=self.peak_pool, peak_live=self.peak_live, head_ready=self.head_ready,
                    group_ready=self.group_ready, scalar_ready=self.scalar_ready, **self.stats)


def controls():
    packets = [(400, "bf16+int8")] * 8
    raw = Service(packets, "raw", 6144, 1, 1, 128, 16, "reuse").run()
    assert raw["finish"] is not None and raw["peak_pool"] == 6144 and raw["matrix_issues"] == 24
    blocked = Service(packets, "raw", 6143, 1, 1, 128, 16, "reuse").run()
    assert blocked["finish"] is None and blocked["seen"] == 15
    early = Service(packets, "project-prefix", 6143, 1, 1, 512, 16, "reuse").run()
    assert early["finish"] is not None and early["encoded_rows"] > 0
    assert early["pre_issues"] % 4 == 0 and early["final_issues"] == 24 - 2*early["encoded_rows"]
    late = Service(packets, "project-group", 6143, 1, 1, 512, 16, "reuse").run()
    assert late["finish"] is None
    return 4


def oracle_controls():
    assert residual_from_two_vectors((1, 2, 3), (1, 0, 0), (0, 1, 0)) == 9
    assert residual_from_two_vectors((1, 2), (1, 0), (2, 0)) == 4
    assert residual_from_two_vectors((1, 2), (0, 0), (0, 0)) == 5
    return 3


def reservation_controls():
    packets = [(400, "bf16+int8")] * 8
    reactive = Service(packets, "project-prefix", 6143, 1, 1, 512, 16, "copy").run()
    reserved = Service(packets, "project-prefix", 6143, 1, 1, 512, 16, "reserved-copy").run()
    assert reactive["finish"] is None and reserved["finish"] is not None
    assert reserved["encoded_rows"] > 0 and reserved["peak_pool"] <= 6143
    return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    oracle_checks = oracle_controls()
    reservation_checks = reservation_controls()
    records = []
    numerical = []
    for block in range(3):
        packets, hashes, oracle = choices(block)
        numerical.append(dict(block=block, hashes=hashes, rows=len(PICKS), original_tile_oracle=oracle,
                              formats={route: Counter(label for _, label in states)
                                       for route, states in packets.items()}))
        for route, cap, gap, issue, lanes, roots, replace in product(
                ROUTES, CAPS, (1, 8), (1, 8), (32, 128), (2, 8), ("reuse", "copy", "reserved-copy")):
            if replace == "reserved-copy" and route != "project-prefix":
                continue
            result = Service(packets[route], route, cap, gap, issue, lanes, roots, replace).run()
            records.append(dict(block=block, route=route, cap=cap, gap=gap, issue=issue, lanes=lanes,
                                roots=roots, replace=replace, **result))
        print(f"Verified sampled GRN/FC2 live-state calendars for block {block}.", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks, oracle_controls=oracle_checks,
                                                           reservation_controls=reservation_checks, numerical=numerical,
                                                           records=records), allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} literal controls and {len(records)} service profiles.")


if __name__ == "__main__":
    main()
