"""Prove joint upper bounds via source supersets and independent window lists."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import zipfile

from audit_conv_budgeted_issues import block_inputs, round_independently
from audit_conv_format_lifetimes import pinned, reconstruct, trace, unpack
from audit_conv_shared_source_decisions import box_support
from audit_conv_shared_spatial_residual import provenance


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-joint-mask-residence-20261216/protocol.json"


def audited_windows(case, inputs, outputs, budget):
    columns = [[] for _ in range(4)]
    caps = [[0] * outputs for _ in range(4)]
    for packet, (row, kernel, inverse) in enumerate(block_inputs(inputs, outputs, case["family"], "im2col")):
        site = inverse.index(1)
        header, delta = round_independently(row, case["bits"])
        assert header == case["records"][packet]["header"]
        errors = []
        for output, aligned in enumerate(kernel):
            caps[site][output] += box_support(row, aligned, 32)[1]
            errors.append(box_support(delta, aligned, 32))
        columns[site].append(errors)
    feasible = []
    for site, taps in enumerate(columns):
        masks = []
        for subset in range(512):
            selected = [row for index, row in enumerate(taps) if subset & (1 << index)]
            for output, cap in enumerate(caps[site]):
                low = sum(row[output][0] for row in selected)
                high = sum(row[output][1] for row in selected)
                value = max(0, cap)
                error = max(value - max(0, cap + low), max(0, cap + high) - value)
                if error * budget > case["amplitude"]:
                    break
            else:
                masks.append(subset)
        feasible.append(sorted(masks, key=lambda value: -value.bit_count()))
    return feasible


def enough_bridges(intervals, limits, needed):
    """Decide whether a quota of equal-size cache intervals can fit."""
    if needed <= 0:
        return True
    candidates = [list(range(start, end)) for start, end, _ in intervals
                  if all(limits[position] for position in range(start, end))]
    candidates.sort(key=len, reverse=True)

    def visit(index, left):
        if left <= 0:
            return True
        if len(candidates) - index < left:
            return False
        active = candidates[index]
        if all(limits[cut] > 0 for cut in active):
            for cut in active:
                limits[cut] -= 1
            accepted = visit(index + 1, left - 1)
            for cut in active:
                limits[cut] += 1
            if accepted:
                return True
        return visit(index + 1, left)

    return visit(0, needed)


def possible(masks, peak, cap):
    events = trace(masks, None, "site-major")
    mandatory, intervals, calls, _ = reconstruct(events, "first-use", 512, 258, 16)
    if max(mandatory) > peak:
        return False
    limits = [(peak - value) // 258 for value in mandatory]
    return enough_bridges(intervals, limits, calls - cap)


def sources_shape():
    shape = []
    for owner in range(16):
        held = [0] * 4
        y, x = divmod(owner, 4)
        for site in range(4):
            row, col = divmod(site, 2)
            if row <= y < row + 3 and col <= x < col + 3:
                held[site] = 1 << (3 * (y - row) + x - col)
        shape.append(held)
    return shape


def unions(rows):
    result = [(0,) * 4]
    for row in rows:
        result += [tuple(a | b for a, b in zip(row, previous, strict=True))
                   for previous in result]
    return result


def enforce_upper(windows, upper, peak, cap):
    # Every feasible narrow owner set extends to a set of cap owners.
    # This independent audit first picks these supersets and then joins
    # their feasible window lists. It does not branch on owner patterns.
    if sum(row[0].bit_count() for row in windows) <= upper:
        return 0
    shape = sources_shape()
    low, high = unions(shape[:8]), unions(shape[8:])
    per_site = [[[(mask, mask.bit_count()) for mask in row if mask & ~allowed == 0]
                 for allowed in range(512)] for row in windows]
    tested, visited = set(), set()
    for owners in combinations(range(16), min(cap, 16)):
        key = sum(1 << owner for owner in owners)
        domains = tuple(a | b for a, b in zip(low[key & 255], high[key >> 8], strict=True))
        if domains in visited:
            continue
        visited.add(domains)
        options = [per_site[site][value] for site, value in enumerate(domains)]
        order = sorted(range(4), key=lambda site: len(options[site]))
        maxima = [0] * 5
        for depth in reversed(range(4)):
            maxima[depth] = maxima[depth + 1] + options[order[depth]][0][1]
        if maxima[0] <= upper:
            continue
        masks = [0] * 4

        def join(depth, score):
            if depth == 4:
                key = tuple(masks)
                if key not in tested:
                    tested.add(key)
                    assert not possible(masks, peak, cap)
                return
            site = order[depth]
            for mask, copies in options[site]:
                if score + copies + maxima[depth + 1] <= upper:
                    break
                masks[site] = mask
                join(depth + 1, score + copies)

        join(0, 0)
    return len(tested)


def archives(spec):
    storage = json.loads(pinned(spec, "residence_protocol").read_text())
    traces = unpack(spec, "residence_evidence", spec["residence_protocol_sha256"])
    window = json.loads(pinned(storage, "window_protocol").read_text())
    independent = unpack(storage, "window_evidence", storage["window_protocol_sha256"])
    owner = json.loads(pinned(window, "owner_protocol").read_text())
    reference = json.loads(pinned(owner, "spatial_protocol").read_text())
    source, numeric, raw, _, _ = provenance(reference)
    shared = unpack(window, "owner_evidence", window["owner_protocol_sha256"])
    return source, [case for case in numeric if case["path"] == "im2col"], raw, shared, independent, traces


def result_counts(report, spec, source, numeric, raw, shared, independent, traces):
    metrics = Counter()
    upper_witness = None
    tested = [item for item in zip(numeric, shared, independent, traces, strict=True)
              if item[0]["bits"] == spec["bits"]]
    names = ("key", "path", "bits", "family")
    for row, (case, owner, window, storage) in zip(report["cases"], tested, strict=True):
        assert all(row[field] == case[field] == owner[field] == window[field] == storage[field]
                   for field in names)
        scope = spec["scope"]
        condition = next(item for item in storage["rows"]
                         if (item["scope"], item["order"], item["acquire"])
                         == (scope, spec["order"], spec["acquisition"]))
        limit = condition["policies"]["shared"]["runs"][0]
        assert row["capacity"] == limit["cap"] and row["conversion_budget"] == limit["conversions"]
        assert row["shared"] == owner["selected"][scope]["safe"]["copies"]
        assert row["independent"] == window["choices"][scope]["safe"]["copies"]
        bounds = audited_windows(case, raw[tuple(case["key"])], source["active_outputs"],
                                 int(scope.split("/")[1]))
        outcome = row["joint"]
        masks = [(outcome["mask"] >> (9 * index)) & 511 for index in range(4)]
        assert all(mask in windows for mask, windows in zip(masks, bounds, strict=True))
        assert outcome["mask"] == sum(mask << (9 * index) for index, mask in enumerate(masks))
        assert outcome["copies"] == sum(x.bit_count() for x in masks)
        assert row["shared"] <= outcome["copies"] <= outcome["upper"] <= row["independent"]
        assert outcome["conversions"] <= limit["conversions"]
        assert possible(masks, limit["cap"], outcome["conversions"])
        assert not possible(masks, limit["cap"], outcome["conversions"] - 1)
        metrics["overbound_masks_ruled_out"] += enforce_upper(bounds, outcome["upper"], limit["cap"],
                                                            limit["conversions"])
        metrics["cases"] += 1
        metrics["exact"] += outcome["copies"] == outcome["upper"]
        metrics["improved"] += outcome["copies"] > row["shared"]
        metrics["attains_independent"] += outcome["copies"] == row["independent"]
        metrics["lost_vs_independent"] += row["independent"] - outcome["copies"]
        metrics["shared_issues"] += 72 - row["shared"]
        metrics["joint_issues"] += 72 - outcome["copies"]
        metrics["independent_issues"] += 72 - row["independent"]
        metrics["shared_conversions"] += limit["conversions"]
        metrics["joint_conversions"] += outcome["conversions"]
        metrics["independent_conversions"] += condition["policies"]["independent"]["runs"][0]["conversions"]
        metrics["producer_nodes"] += outcome["nodes"]
        metrics["max_producer_nodes"] = max(metrics["max_producer_nodes"], outcome["nodes"])
        gain = outcome["copies"] - row["shared"]
        if gain and (upper_witness is None or gain > upper_witness["gain"]):
            upper_witness = dict(**{key: row[key] for key in ("key", "family", "capacity",
                                                            "conversion_budget", "shared",
                                                            "independent", "joint")}, gain=gain)
    return dict(metrics=dict(metrics), witness=upper_witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = result_counts(report, spec, *archives(spec))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
