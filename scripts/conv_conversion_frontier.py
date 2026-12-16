"""Optimize conversion calls near the independent matrix issue optimum."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from bf16_common_lattice import grouped
from conv_format_lifetimes import frozen, lifetime, records, requests, retain
from conv_joint_mask_residence import archives, copies_by_owner, feasible_windows


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-conversion-frontier-20261216/protocol.json"


def owner_bits():
    table = [[0] * 9 for _ in range(4)]
    for owner, group in enumerate(copies_by_owner()):
        for _, site, tap in group:
            table[site][tap] = 1 << owner
    return table


def fixed_cost(masks, capacity):
    state = lifetime(requests("site-major", masks, None), "first-use", 512, 258)
    if max(state["baseline"]) > capacity:
        return None
    limits = [(capacity - cut) // 258 for cut in state["baseline"]]
    return state["conversions"] - len(retain(state["optional"], limits))


class ConversionSearch:
    def __init__(self, windows, limits, candidate, budget, capacity):
        incidence = owner_bits()
        self.windows = [
            [(mask, mask.bit_count(), sum(code for tap, code in enumerate(bits) if mask & (1 << tap)))
             for mask in family]
            for family, bits in zip(windows, incidence, strict=True)
        ]
        self.order = sorted(range(4), key=lambda site: len(self.windows[site]))
        self.maximum = [0] * 5
        for depth in reversed(range(4)):
            self.maximum[depth] = self.maximum[depth + 1] + self.windows[self.order[depth]][0][1]
        self.capacity = capacity
        self.limits = limits
        self.best = [dict(target=target, conversions=budget, masks=list(candidate),
                          copies=sum(x.bit_count() for x in candidate)) for target in limits]
        self.leaves = 0

    def scan(self, depth, copies, owners, masks):
        # A partial mask already requires at least one conversion per active source.
        possible = copies + self.maximum[depth]
        costs = owners.bit_count()
        active = [entry for entry in self.best
                  if possible >= entry["target"] and costs < entry["conversions"]]
        if not active:
            return
        if depth == 4:
            self.leaves += 1
            q = fixed_cost(masks, self.capacity)
            if q is not None:
                for entry in active:
                    if q < entry["conversions"]:
                        entry.update(conversions=q, masks=masks.copy(), copies=copies)
            return
        site = self.order[depth]
        floor = min(entry["target"] for entry in active) - copies - self.maximum[depth + 1]
        for mask, gain, source in self.windows[site]:
            if gain < floor:
                break
            masks[site] = mask
            self.scan(depth + 1, copies + gain, owners | source, masks)

    def solve(self):
        self.scan(0, 0, 0, [0] * 4)
        return self.best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    joint = json.loads(frozen(spec, "joint_protocol"))
    result = records(frozen(spec, "joint_evidence"))
    assert result["protocol_sha256"] == spec["joint_protocol_sha256"]
    source, numeric, _, windows, traces = archives(joint)
    raw = {key: [(a >> 16, b >> 16) for a, b in values]
           for capture in source["archives"] for key, values in grouped(capture, source)}
    study = []
    eligible = [row for row in zip(numeric, windows, traces, strict=True) if row[0]["bits"] == 8]
    for (case, prior, residence), match in zip(eligible, result["cases"], strict=True):
        ident = ("key", "bits", "family", "path")
        assert all(case[field] == prior[field] == residence[field] == match[field] for field in ident)
        baseline = prior["choices"][joint["scope"]]["safe"]
        assert baseline["copies"] == match["independent"]
        masks = baseline["masks"]
        capacity = match["capacity"]
        calls = fixed_cost(masks, capacity)
        assert calls is not None
        limits = [max(0, baseline["copies"] - deficit) for deficit in spec["max_issue_deficits"]]
        model = feasible_windows(case, raw[tuple(case["key"])], source["active_outputs"], 32, 64)
        search = ConversionSearch(model, limits, masks, calls, capacity)
        outcomes = search.solve()
        study.append(dict(**{key: case[key] for key in ident}, capacity=capacity,
                          before=calls, frontier=outcomes, tested_masks=search.leaves))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=study)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Optimized three converter thresholds in {len(study)} cases", flush=True)


if __name__ == "__main__":
    main()
