"""Optimize certified copy decisions under persistent storage and conversion limits."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped
from conv_budgeted_issues import blocks, weights
from conv_format_lifetimes import frozen, lifetime, records, retain
from conv_independent_window_optimum import vectors
from conv_joint_relu import block_support
from conv_shared_source_decisions import load_sources


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-joint-mask-residence-20261216/protocol.json"
SITES = tuple((site, tap) for site, tap in product(range(4), range(9)))


def archives(spec):
    storage = json.loads(frozen(spec, "residence_protocol"))
    traces = records(frozen(spec, "residence_evidence"))
    assert traces["protocol_sha256"] == spec["residence_protocol_sha256"]
    window = json.loads(frozen(storage, "window_protocol"))
    independent = records(frozen(storage, "window_evidence"))
    assert independent["protocol_sha256"] == storage["window_protocol_sha256"]
    owner = json.loads(frozen(window, "owner_protocol"))
    source, numeric, _ = load_sources(owner)
    owners = records(frozen(window, "owner_evidence"))
    assert owners["protocol_sha256"] == window["owner_protocol_sha256"]
    return source, [case for case in numeric if case["path"] == "im2col"], owners["cases"], independent["cases"], traces["cases"]


def feasible_windows(case, raw, outputs, size, budget):
    filters = weights(256, outputs, case["family"])
    deltas, upper = [[] for _ in range(4)], [[0] * outputs for _ in range(4)]
    for packet, block in enumerate(blocks(raw, filters, outputs, "im2col")):
        site = packet // 9
        moments = block_support(*block, case["bits"], size, 1, case["records"][packet]["header"])
        contribution = []
        for output, coord in enumerate(range(site, 4 * outputs, 4)):
            upper[site][output] += moments["source"][coord]
            contribution.extend((moments["upper"][coord], -moments["lower"][coord]))
        deltas[site].append(contribution)
    result = []
    for intervals, caps in zip(deltas, upper, strict=True):
        target = case["amplitude"] // budget
        limits = []
        for output, cap in enumerate(caps):
            limits.append((2 * output, target - min(0, cap)))
            if cap * budget > case["amplitude"]:
                limits.append((2 * output + 1, target))
        result.append([mask for mask, delta in vectors(intervals)
                       if all(delta[index] <= limit for index, limit in limits)])
    return result


def copies_by_owner():
    result = [[] for _ in range(16)]
    for index, (site, tap) in enumerate(SITES):
        y, x = divmod(site, 2)
        r, c = divmod(tap, 3)
        result[4 * (y + r) + x + c].append((index, site, tap))
    return result


def split_trace(group, pattern):
    return [(index, (pattern >> use) & 1) for use, (index, _, _) in enumerate(group)]


class JointSearch:
    """Branch on chronological source masks, with an independent-window relaxation."""

    def __init__(self, windows, lists, peak, allowed, limit):
        self.popcounts = [tuple(mask.bit_count() for mask in row) for row in windows]
        self.window_domains = tuple((1 << len(row)) - 1 for row in windows)
        self.taps = [
            [sum(1 << k for k, mask in enumerate(row) if mask & (1 << tap))
             for tap in range(9)]
            for row in windows
        ]
        self.order = sorted(range(16), key=lambda owner: (-len(lists[owner]), owner))
        self.owners = lists
        self.options = [self.options_for(owner) for owner in self.order]
        self.peak, self.allowed, self.limit = peak, allowed, limit
        self.nodes = 0
        self.unresolved_upper = 0

    def options_for(self, owner):
        group = self.owners[owner]
        options = []
        for pattern in range(1 << len(group)):
            compatible = []
            for local, (_, site, tap) in enumerate(group):
                domain = self.taps[site][tap]
                compatible.append((site, domain if (pattern >> local) & 1 else ~domain))
            state = lifetime([split_trace(group, pattern)], "first-use", 512, 258)
            mandatory = state["baseline"]
            bridges = [value[:2] for value in state["optional"]]
            options.append((pattern, pattern.bit_count(), compatible, mandatory, bridges, state["conversions"]))
        return sorted(options, key=lambda row: (-row[1], row[-1], row[0]))

    def bound(self, domains, depth, copies, remaining):
        window_upper = sum(self.popcounts[site][(mask & -mask).bit_length() - 1]
                           for site, mask in enumerate(domains))
        if remaining <= 0:
            return min(window_upper, copies)
        possible = [
            sum(bool(self.taps[site][tap] & domains[site])
                for _, site, tap in self.owners[owner])
            for owner in self.order[depth:]
        ]
        possible.sort(reverse=True)
        return min(window_upper, copies + sum(possible[:remaining]))

    def leaf(self, mask, copies, mandatory, bridges, calls):
        capacity = [(self.peak - value) // 258 for value in mandatory]
        selected = retain([(*bridge, 0) for bridge in bridges], capacity)
        used = calls - len(selected)
        if used <= self.allowed and copies > self.best["copies"]:
            self.best = dict(mask=mask, copies=copies, conversions=used)

    def visit(self, depth, domains, copies, used, mask, mandatory, bridges, calls):
        upper = self.bound(domains, depth, copies, self.allowed - used)
        if upper <= self.best["copies"]:
            return
        if self.nodes >= self.limit:
            self.unresolved_upper = max(self.unresolved_upper, upper)
            return
        self.nodes += 1
        if depth == len(self.order):
            self.leaf(mask, copies, mandatory, bridges, calls)
            return
        group = self.owners[self.order[depth]]
        for pattern, count, compatible, fixed, optional, minimum in self.options[depth]:
            distinct = used + bool(pattern)
            if distinct > self.allowed:
                continue
            next_domains = list(domains)
            for site, permitted in compatible:
                next_domains[site] &= permitted
            if not all(next_domains):
                continue
            next_mandatory = [a + b for a, b in zip(mandatory, fixed, strict=True)]
            if max(next_mandatory) > self.peak:
                continue
            next_mask = mask | sum(1 << slot for bit, (slot, _, _) in enumerate(group)
                                   if (pattern >> bit) & 1)
            self.visit(depth + 1, next_domains, copies + count, distinct, next_mask,
                       next_mandatory, bridges + optional, calls + minimum)

    def solve(self, shared):
        self.best = shared.copy()
        self.visit(0, self.window_domains, 0, 0, 0, [0] * 37, [], 0)
        return dict(**self.best, upper=max(self.best["copies"], self.unresolved_upper), nodes=self.nodes)


def solve(case, owner, window, trace, raw, channels, spec):
    fields = ("key", "path", "family", "bits")
    assert all(case[field] == owner[field] == window[field] == trace[field] for field in fields)
    scope, order, acquisition = (spec[key] for key in ("scope", "order", "acquisition"))
    selected = next(row for row in trace["rows"] if (row["scope"], row["order"], row["acquire"])
                    == (scope, order, acquisition))
    peak = selected["policies"]["shared"]["runs"][0]["cap"]
    q_budget = selected["policies"]["shared"]["runs"][0]["conversions"]
    shared = owner["selected"][scope]["safe"]
    groups = copies_by_owner()
    initial = sum(1 << slot for index, group in enumerate(groups) for slot, _, _ in group
                  if (shared["mask"] >> index) & 1)
    numerical = feasible_windows(case, raw, channels, 32, int(scope.split("/")[1]))
    optimizer = JointSearch(numerical, groups, peak, q_budget, spec["node_limit"])
    result = optimizer.solve(dict(mask=initial, copies=shared["copies"], conversions=q_budget))
    return {**{field: case[field] for field in fields}, "capacity": peak, "conversion_budget": q_budget,
            "shared": shared["copies"], "independent": window["choices"][scope]["safe"]["copies"],
            "joint": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    source, numeric, owners, windows, lifetime_rows = archives(spec)
    raw = {key: [(a >> 16, b >> 16) for a, b in values]
           for capture in source["archives"] for key, values in grouped(capture, source)}
    results = [solve(case, owner, window, trace, raw[tuple(case["key"])], source["active_outputs"], spec)
               for case, owner, window, trace in zip(numeric, owners, windows, lifetime_rows, strict=True)
               if case["bits"] == spec["bits"]]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=results)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Optimized matrix issue counts at the shared conversion budget in {len(results)} cases", flush=True)


if __name__ == "__main__":
    main()
