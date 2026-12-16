"""Verify continuous ReLU admission bounds from primal and dual witnesses."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_budgeted_issues import block_inputs, round_independently
from audit_conv_joint_relu import load_inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-relu-box-limit-20261216/protocol.json"


def vertex_range(terms, bias, numerator, denominator):
    """Find both slope extremes on a supporting face, in branch coordinates."""
    smallest = [0, bias]
    largest = [0, bias]
    for a, b, low, high in terms:
        projection = (denominator - numerator) * a + numerator * b
        if projection:
            lower = upper = high if projection > 0 else low
        elif b >= a:
            lower, upper = low, high
        else:
            lower, upper = high, low
        smallest[0] += a * lower
        smallest[1] += b * lower
        largest[0] += a * upper
        largest[1] += b * upper
    return smallest, largest


def segment_maximum(a, b):
    candidates = [Fraction(min(a)), Fraction(min(b))]
    da = a[1] - a[0]
    db = b[1] - b[0]
    if da * db < 0:
        t = Fraction(da, da - db)
        candidates.append(a[0] + t * (b[0] - a[0]))
    return max(candidates)


def coordinates(blocks, coord, selected, negative):
    for index, (values, delta, ranges, inverse) in enumerate(blocks):
        gain = 2 * inverse[coord % 4]
        if not gain:
            continue
        lane_ranges = ranges[coord // 4]
        for x, e, (low, high) in zip(values, delta, lane_ranges, strict=True):
            z = gain * x
            e = gain * e if index in selected else 0
            yield (-e, z, low, high) if negative else (e, z + e, low, high)


def prepare(raw, source, case, group):
    prepared = []
    for row, weights, inverse in block_inputs(
        raw, source["active_outputs"], case["family"], case["path"]
    ):
        _, residual = round_independently(row, case["bits"])
        bounds = []
        for kernel in weights:
            limits = []
            for start in range(0, len(row), group):
                slab = kernel[start:start + group]
                limits.extend([(min(slab), max(slab))] * len(slab))
            bounds.append(limits)
        prepared.append((row, residual, bounds, inverse))
    return prepared


def dual_check(terms, offset, direction):
    numerator, denominator = direction
    assert 0 <= numerator <= denominator and denominator > 0
    left, right = vertex_range(terms, offset, numerator, denominator)
    upper = Fraction((denominator - numerator) * left[0] + numerator * left[1], denominator)
    assert upper == Fraction((denominator - numerator) * right[0] + numerator * right[1],
                             denominator)
    return upper, segment_maximum(left, right)


def prove(row, tolerance, case, prepared):
    selected = set(case["order"][:row["prefix"]])
    refs = case["reference"]

    def bias(coord):
        return 0 if row["receiver"] == "relu" else -refs[4 * (coord // 4) + 1]

    if "exclusion" in row:
        assert set(row) == {"receiver", "prefix", "easiest", "exclusion"}
        coord, direction, mode, *cut = row["exclusion"]
        assert 0 <= coord < len(refs) and direction in (0, 1)
        terms = list(coordinates(prepared, coord, selected, direction))
        if mode == "chord":
            assert not cut
            a = vertex_range(terms, bias(coord), 0, 1)[1]
            b = vertex_range(terms, bias(coord), 1, 1)[0]
            witness = segment_maximum(a, b)
        else:
            assert mode == "support"
            _, witness = dual_check(terms, bias(coord), cut)
        assert witness > tolerance
        return None

    assert set(row) == {"receiver", "prefix", "easiest", "bound", "tight", "directions"}
    bound = Fraction(*row["bound"])
    assert 0 <= bound <= tolerance and len(row["directions"]) == 2 * len(refs)
    tight = row["tight"]
    assert bool(tight) == bool(bound)
    witnessed = False
    for index, cut in enumerate(row["directions"]):
        coord, sign = divmod(index, 2)
        terms = coordinates(prepared, coord, selected, sign)
        upper, lower = dual_check(terms, bias(coord), cut)
        assert upper <= bound
        if [coord, sign] == tight:
            assert upper == lower == bound
            witnessed = True
    assert witnessed or bound == 0
    return bound


def evaluate(case, saved, rows, raw, source, size, denom, audit):
    assert all(case[k] == saved[k] for k in ("key", "path", "family", "bits"))
    view = next(item for item in saved["views"] if item["group"] == size)
    scopes = view["selected"]
    realized = {(row["receiver"], row["prefix"]): row["bounds"][-1]
                for row in view["stats"]}
    budgets = source["budget_denominators"]
    eligible = {}
    for receiver in ("relu", "threshold"):
        for budget in budgets:
            previous = scopes[f"{receiver}/{budget}"]["joint"]
            for prefix in range(previous + 1, len(case["order"]) + 1):
                if realized[receiver, prefix] * budget <= case["amplitude"] * denom:
                    eligible.setdefault((receiver, prefix), set()).add(budget)

    keys = [(row["receiver"], row["prefix"]) for row in rows]
    assert len(set(keys)) == len(keys) and set(keys) == set(eligible)
    choices = {key: counts["joint"] for key, counts in scopes.items()}
    if rows:
        prepared = prepare(raw, source, case, size)
    for row, key in zip(rows, keys, strict=True):
        possible = eligible[key]
        assert row["easiest"] == min(possible)
        tolerance = Fraction(case["amplitude"], row["easiest"])
        bound = prove(row, tolerance, case, prepared)
        if bound is None:
            audit[row["exclusion"][2] + "_exclusions"] += 1
        else:
            assert bound * denom >= realized[key]
            audit["exact_recoverable_prefixes"] += 1
            for budget in possible:
                if bound * budget <= case["amplitude"]:
                    scope = f"{key[0]}/{budget}"
                    choices[scope] = max(choices[scope], key[1])
    for scope, chosen in choices.items():
        counts = scopes[scope]
        assert counts["joint"] <= chosen <= counts["realized"]
        audit["settings"] += 1
        audit["original_gap"] += counts["joint"] < counts["realized"]
        audit["recovered_settings"] += chosen > counts["joint"]
        audit["remaining_settings"] += chosen < counts["realized"]
        audit["recovered_issues_over_grid"] += chosen - counts["joint"]
    return choices


def controls():
    terms = [(-1, 2, 0, 1), (2, -1, 0, 1)]
    upper, lower = dual_check(terms, 0, (1, 2))
    assert upper == lower == 1
    assert dual_check(terms, 0, (0, 1))[0] == 2

    # These branch endpoints correspond to z=1-2w, e=w.
    second = [(1, -1, 0, 1)]
    optimum, witness = dual_check(second, 1, (1, 2))
    assert optimum == witness == Fraction(1, 2)

    # An out-of-range support direction cannot be accepted.
    try:
        dual_check(second, 1, (3, 2))
    except AssertionError:
        pass
    else:
        raise AssertionError("invalid direction accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = {}
    for name in ("joint_protocol", "joint_evidence"):
        payload = (ROOT / spec[name]).read_bytes()
        assert sha256(payload).hexdigest() == spec[f"{name}_sha256"]
        parent[name] = payload
    parent_protocol = json.loads(parent["joint_protocol"])
    source, expected, raw = load_inputs(parent_protocol)
    with zipfile.ZipFile(ROOT / spec["joint_evidence"]) as archive:
        saved = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    output = json.loads(gzip.decompress((args.directory / "certificates.json.gz").read_bytes()))
    assert output["protocol_sha256"] == sha256(protocol).hexdigest()
    audit = Counter()
    by_path = {"im2col": Counter(), "winograd": Counter()}
    issues = Counter()
    int8_pairs = {}
    controls()
    for case, previous, rows in zip(expected, saved, output["certificates"], strict=True):
        path = case["path"]
        counters = Counter()
        chosen = evaluate(case, previous, rows, raw[tuple(case["key"])], source,
                          spec["range_lanes"], parent_protocol["direction_denominator"], counters)
        by_path[path].update(counters)
        audit.update(counters)
        if case["bits"] == 8:
            count = chosen["relu/64"]
            issues[path] += 2 * len(case["order"]) - count
            key = tuple(case["key"]), case["family"]
            int8_pairs.setdefault(key, {})[path] = count
    wins = sum(4096 - 254 * (item["im2col"] - item["winograd"]) < 0
               for item in int8_pairs.values())
    result = dict(total=dict(audit), paths={key: dict(val) for key, val in by_path.items()},
                  path_cases=len(expected), int8_relu_64_issues=dict(issues),
                  int8_relu_64_direct_local_traffic_wins=wins, int8_pairs=len(int8_pairs))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
