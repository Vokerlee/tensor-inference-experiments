"""Check constrained packing, exact rebase and projected dot products."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from audit_bf16_common_lattice import domain
from audit_conv_lattice_promotion import AXIS, exact_domain, integer
from conv_packet_coalescing import capture, native_cover


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-packet-coalescing-20261216/protocol.json"
POLICIES = ("wide", "ordered", "regroup", "segmented", "ordered_optional", "regroup_optional")


def interval(block, width):
    domains = [(domain(word, width)[0] if word is not None else exact_domain(value, width))
               for value, word in block]
    if None in domains:
        return None
    left, right = max(pair[0] for pair in domains), min(pair[1] for pair in domains)
    return [left, right] if left <= right else None


def reconstruct(pairs, path):
    spatial = []
    for offset in range(0, len(pairs), 8):
        tile = [None] * 16
        for position, (left, right) in enumerate(pairs[offset:offset+8]):
            tile[position], tile[position + 8] = (integer(left), left), (integer(right), right)
        spatial.append(tile)
    operands = []
    if path == "im2col":
        for dy, dx in product(range(2), repeat=2):
            operands.append([(tile[(dy + i) * 4 + dx + j]) for i, j in product(range(3), repeat=2)
                             for tile in spatial])
    else:
        for a,b in product(AXIS, repeat=2):
            values = []
            for tile in spatial:
                total = sum(sign_x * sum(sign_y * tile[4*y+x][0] for y, sign_y in a)
                            for x, sign_x in b)
                values.append((total, None))
            operands.append(values)
    return operands


def div_round_up(n, d):
    return len(range(0, n, d))


def reverse_cover(intervals, capacity):
    remaining = [(pair[0], pair[1], index) for index, pair in enumerate(intervals) if pair is not None]
    count = 0
    while remaining:
        point = max(lo for lo, _, _ in remaining)
        candidates = sorted((lo, hi, index) for lo, hi, index in remaining if hi >= point)
        selected = set(candidates[-capacity:])
        assert selected
        remaining = [entry for entry in remaining if entry not in selected]
        count += 1
    return count


def ordered_optimum(intervals, narrow_cap, wide_cap, promote=False):
    cost = [0] + [len(intervals) + 1] * len(intervals)
    for end in range(1, len(intervals) + 1):
        for start in range(max(0, end-max(narrow_cap, wide_cap)), end):
            section = intervals[start:end]
            if end - start <= wide_cap and (promote or all(entry is None for entry in section)):
                cost[end] = min(cost[end], cost[start] + 1)
            if (end - start <= narrow_cap and all(entry is not None for entry in section)
                    and max(lo for lo, _ in section) <= min(hi for _, hi in section)):
                cost[end] = min(cost[end], cost[start] + 1)
    return cost[-1]


def verify_plan(name, batches, intervals, coded_blocks, width, tiny, wide):
    indices, total = [], 0
    counters = Counter(issues=len(batches), native_issues=0, header_bytes=0)
    for issue_header, packets in batches:
        assert packets
        capacity = wide if issue_header is None else tiny
        assert len(packets) <= capacity
        indices.extend(packets)
        if issue_header is None:
            assert (name in ("wide", "ordered_optional", "regroup_optional")
                    or all(intervals[packet] is None for packet in packets))
            total += sum(value * weight for packet in packets for value, weight in coded_blocks[packet])
            continue
        if name == "segmented":
            assert len(issue_header) == len(packets)
            exponents = issue_header
        else:
            assert name in ("ordered", "regroup", "ordered_optional", "regroup_optional")
            exponents = [issue_header] * len(packets)
        counters["native_issues"] += 1
        counters["header_bytes"] += len(issue_header) * 2 if name == "segmented" else 2
        for packet, exponent in zip(packets, exponents, strict=True):
            lower, upper = intervals[packet]
            assert lower <= exponent <= upper
            quantum = 1 << (exponent + 148)
            subtotal = 0
            for value, weight in coded_blocks[packet]:
                quotient, remainder = divmod(value, quantum)
                assert remainder == 0 and -(1 << (width-1)) <= quotient < 1 << (width-1)
                subtotal += quotient * weight
            total += subtotal * quantum
    assert sorted(indices) == list(range(len(intervals)))
    assert name not in ("ordered", "ordered_optional") or indices == sorted(indices)
    expected = sum(value * weight for block in coded_blocks for value, weight in block)
    assert total == expected
    # The same exact scalar receiver is applied after recombination.
    assert max(0, total - (1 << 148)) == max(0, expected - (1 << 148))
    return counters


def audit_row(row, operands, protocol):
    width, packet = row["width"], row["packet"]
    assert width == row["bits"] + (2 if row["path"] == "winograd" else 0)
    narrow = (256 if width <= 8 else 128) // packet
    wide = protocol["wide_issue_lanes"] // packet
    counts = defaultdict(Counter)
    assert len(row["tasks"]) == len(operands)
    for task, operand in zip(row["tasks"], operands, strict=True):
        blocks = [operand[start:start + packet] for start in range(0, len(operand), packet)]
        intervals = [interval(block, width) for block in blocks]
        assert task["intervals"] == intervals
        assert all(len(block) == packet for block in blocks)
        # Match RHS indices to their original reduction positions. We use
        # exact small signed weights as an algebra check, not model weights.
        coded = [tuple((value << 15, ((index * packet + lane) % 5) - 2)
                       for lane, (value, _) in enumerate(block))
                 for index, block in enumerate(blocks)]
        raw_count = intervals.count(None)
        lower = {
            "wide": div_round_up(len(blocks), wide),
            "ordered": ordered_optimum(intervals, narrow, wide),
            "regroup": reverse_cover(intervals, narrow) + div_round_up(raw_count, wide),
            "segmented": div_round_up(len(blocks) - raw_count, narrow) + div_round_up(raw_count, wide),
            "ordered_optional": ordered_optimum(intervals, narrow, wide, promote=True),
        }
        groups = sorted((len(indices) for header, indices in task["plans"]["regroup"]
                         if header is not None), reverse=True)
        lower["regroup_optional"] = min(
            keep + div_round_up(len(blocks) - sum(groups[:keep]), wide)
            for keep in range(len(groups) + 1)
        )
        assert set(task["plans"]) == set(POLICIES)
        for name, batches in task["plans"].items():
            data = verify_plan(name, batches, intervals, coded, width, narrow, wide)
            assert data["issues"] == lower[name]
            totals = counts[name]
            totals.update(data)
            reordered = name in ("regroup", "segmented", "regroup_optional")
            totals["rhs_index_bytes"] += 2 * len(blocks) if reordered and data["native_issues"] else 0
            totals["lhs_bytes"] += protocol["operand_bytes"] * data["issues"]
            totals["external_return_bytes"] += protocol["return_bytes"] * data["issues"]
            totals["local_sum_return_bytes"] += protocol["return_bytes"]
    assert row["counts"] == {key: dict(value) for key, value in counts.items()}


def exhaustive_cover():
    alphabet = [(start, end) for start in range(3) for end in range(start, 3)]
    controls = 0
    for extent in range(1, 7):
        for intervals in combinations_with_replacement(alphabet, extent):
            for capacity in range(1, 5):
                @cache
                def optimum(mask):
                    if not mask:
                        return 0
                    first = (mask & -mask).bit_length() - 1
                    result = extent
                    subset = mask
                    while subset:
                        if subset & (1 << first) and subset.bit_count() <= capacity:
                            members = [intervals[i] for i in range(extent) if subset & (1 << i)]
                            if max(lo for lo, _ in members) <= min(hi for _, hi in members):
                                result = min(result, 1 + optimum(mask ^ subset))
                        subset = (subset - 1) & mask
                    return result

                assert len(native_cover(intervals, capacity)) == optimum((1 << extent) - 1)
                controls += 1
    return controls


def reject(callback):
    try:
        callback()
    except AssertionError:
        return
    raise AssertionError("Corruption accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    source = (ROOT / protocol["source"]).read_bytes()
    assert sha256(source).hexdigest() == protocol["source_sha256"]
    source_protocol = json.loads(source)
    raw = json.loads(gzip.decompress((args.directory / "plans.json.gz").read_bytes()))
    assert raw["protocol_sha256"] == sha256(protocol_bytes).hexdigest()
    data = {}
    for spec in source_protocol["archives"]:
        for key, raw_pairs in capture(spec, source_protocol, protocol):
            pairs = [(a >> 16, b >> 16) for a, b in raw_pairs]
            for path in ("im2col", "winograd"):
                data[key, path] = reconstruct(pairs, path)
    records = raw["records"]
    expected = {(key, path, bits, packet) for key, path in data
                for bits, packet in product(protocol["source_bits"], protocol["packet_lanes"])}
    assert {(tuple(row["key"]), row["path"], row["bits"], row["packet"]) for row in records} == expected
    assert len(records) == len(expected)
    totals, outcomes, best_examples = defaultdict(Counter), Counter(), {}
    for row in records:
        audit_row(row, data[tuple(row["key"]), row["path"]], protocol)
        family = "LTX" if row["key"][0].startswith("LTX") else "SANA"
        config = f'{family}/{row["path"]}/{row["bits"]}/{row["packet"]}'
        stats = totals[config]
        stats["cases"] += 1
        baseline = row["counts"]["wide"]["issues"]
        for name, metrics in row["counts"].items():
            stats.update({f"{name}/{key}": value for key, value in metrics.items()})
            if name != "wide":
                projected = metrics["issues"]
                relation = "lower" if projected < baseline else "tie" if projected == baseline else "higher"
                outcomes[f"{config}/{name}/{relation}"] += 1
                if projected < baseline:
                    best_examples.setdefault(f"{config}/{name}", {
                        k: row[k] for k in ("key", "path", "bits", "packet", "width", "counts")
                    })
    row = records[0]
    target = data[tuple(row["key"]), row["path"]]
    tasks = row["tasks"]
    first = tasks[0]
    reject(lambda: audit_row(row | {"width": 0}, target, protocol))
    bad = first | {"plans": first["plans"] | {"regroup": [[None, [0, 0]], *first["plans"]["regroup"][1:]]}}
    reject(lambda: audit_row(row | {"tasks": [bad, *tasks[1:]]}, target, protocol))
    reject(lambda: audit_row(row | {"counts": {}}, target, protocol))
    result = dict(cases=len(records), small_exact_controls=exhaustive_cover(), rejected=3,
                  totals={key: dict(value) for key,value in sorted(totals.items())},
                  outcomes=dict(sorted(outcomes.items())), witnesses=best_examples)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['cases']} complete slice cases and {result['small_exact_controls']} exact covers",
          flush=True)


if __name__ == "__main__":
    main()
