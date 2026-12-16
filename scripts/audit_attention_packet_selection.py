"""Exhaustively check native packet plans and error against both references."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from attention_packet_selection import CAPTURE, MENUS, PROTOCOL
from attention_value_certificate import heads
from audit_attention_native_coalescing import canonical, table
from audit_attention_selective_precision import residue
from audit_attention_value_certificate import enclosure, summarize


BOOK = tuple(Fraction(raw, 512) if raw < 8 else (8 + raw % 8) * Fraction(2) ** (raw // 8 - 10)
             for raw in range(127))


def e4(values):
    largest = max(map(abs, values))
    if not largest:
        return list(values)
    step = Fraction(2) ** (largest.bit_length() - 8)
    while 448 * (step / 2) >= largest:
        step /= 2
    decoded = []
    for x in values:
        scaled = Fraction(abs(x), step)
        above = bisect_left(BOOK, scaled)
        candidates = set((above, max(0, above - 1)))
        code = min(candidates, key=lambda a: (abs(scaled - BOOK[a]), a % 2))
        value = BOOK[code] * step
        assert value.denominator == 1
        decoded.append((-1 if x < 0 else 1) * int(value))
    return decoded


def bf16(x, exponent):
    if not x:
        return 0
    gap = max(abs(x).bit_length() - 8, -133 - exponent, 0)
    divisor = 2 ** gap
    return round(Fraction(x, divisor)) * divisor


def prepare(p, v, ep, ev):
    probs = [[bf16(x, ep) for x in row] for row in p]
    dim = len(v[0])
    blob = e4([x for row in v for x in row])
    assert all(x == bf16(x, ev) for x in blob)
    return probs, [blob[i:i + dim] for i in range(0, len(blob), dim)]


def rebase(v, table8):
    choices = None
    for x in set(v) - {0}:
        odd, exp = canonical(x, 0)
        scales = {exp - code for code in table8[odd]}
        choices = scales if choices is None else choices & scales
        if not choices:
            return False
    return True


def compile_choices(p, v, width):
    table8 = table("e4m3fn")
    labels = {}
    for start in range(0, len(v), 2 * width):
        middle = min(len(v), start + 2 * width)
        end = min(len(v), start + 4 * width)
        stats = summarize(v[start:end], [list(range(end - start))])
        labels[start, middle, "bf16"] = [(row[start:middle], (0,) * 128, (0,) * 128) for row in p]
        for variant in ("direct", "rebase"):
            options = []
            for row in p:
                plain = row[start:end]
                if variant == "direct":
                    coded = e4(plain)
                    diff = [q - x for q, x in zip(coded, plain, strict=True)]
                else:
                    diff = [dx for i in range(0, len(plain), width)
                            for dx in residue(plain[i:i + width], 4, "nearest")]
                    coded = [x + dx for x, dx in zip(plain, diff, strict=True)]
                    if not rebase(coded, table8):
                        options.append(None)
                        continue
                lower, upper = enclosure(diff, stats, True)
                exact = tuple(sum(x * a for x, a in zip(diff, component, strict=True))
                              for component in zip(*v[start:end], strict=True))
                assert all(a <= e <= b for a, e, b in zip(lower, exact, upper, strict=True))
                options.append((coded, tuple(upper + [-a for a in lower]), exact + tuple(-x for x in exact)))
            labels[start, end, variant] = options
    return labels


def reference_optima(labels, limits, n, rows, denominators):
    by_start = defaultdict(list)
    for (start, end, format_name), record in labels.items():
        by_start[start].append((end, format_name, record))
    results = {}
    zeros = (0,) * 128

    def enumerate_paths(start, kinds, seen, length):
        if start == n:
            menus = [name for name, allowed in MENUS.items() if kinds.issubset(allowed)]
            for denominator in denominators:
                for eid, evidence in enumerate(("signed", "exact")):
                    admissible = [i for i, outcomes in enumerate(seen)
                                  if outcomes is not None and max(outcomes[eid]) * denominator <= limits[i]]
                    signatures = admissible + [rows] if len(admissible) == rows else admissible
                    for menu, idx in product(menus, signatures):
                        key = menu, denominator, evidence, idx
                        results[key] = min(length, results.get(key, n))
            return
        for end, mode, outcomes in by_start[start]:
            next_state = []
            for previous, candidate in zip(seen, outcomes, strict=True):
                if previous is None or candidate is None:
                    next_state.append(None)
                else:
                    next_state.append(tuple(tuple(x+y for x, y in zip(a, b, strict=True))
                                            for a, b in zip(previous, candidate[1:], strict=True)))
            if any(state is not None for state in next_state):
                new_kinds = kinds.union({mode}) if mode != "bf16" else kinds
                enumerate_paths(end, new_kinds, next_state, length + 1)

    enumerate_paths(0, set(), [(zeros, zeros)] * rows, 0)
    return results


def audit_path(path, row, labels, v, raw_p, raw_v, tol, denominator, test):
    covered = []
    errors = [0] * 128
    exact = [0] * 128
    last = 0
    field = 1 if test == "signed" else 2
    for start, end, mode in path:
        assert last == start
        last = end
        choice = labels[start, end, mode][row]
        covered.extend(choice[0])
        errors = [a + b for a, b in zip(errors, choice[field], strict=True)]
        exact = [a + b for a, b in zip(exact, choice[2], strict=True)]
    assert last == len(v) == len(covered)
    assert max(errors) * denominator <= tol and max(exact) * denominator <= tol
    acc = []
    for column, reference in zip(zip(*v, strict=True), zip(*raw_v, strict=True), strict=True):
        acc.append(sum(q*x for q, x in zip(covered, column, strict=True))
                   - sum(q*x for q, x in zip(raw_p, reference, strict=True)))
    return max(map(abs, acc))


def costs(paths, spec):
    flat = [operation for path in paths for operation in path]
    count_bf16 = sum(mode == "bf16" for _, _, mode in flat)
    groups = {(a, b, mode == "bf16") for a, b, mode in flat}
    out = spec["output_lanes"]
    return dict(issues=len(flat), bf16_issues=count_bf16, rhs_panels=len(groups),
                lhs_bytes=len(flat)*spec["lhs_bytes"], return_bytes=len(flat)*out*spec["return_bytes_per_lane"],
                rhs_catalog_bytes=len(groups)*out*spec["lhs_bytes"])


def audit_head(case, raw_p, raw_v, ep, ev, spec, totals, examples):
    keys, width = len(raw_v), spec["logical_key_block"]
    assert case["keys"] == keys
    p, v = prepare(raw_p, raw_v, ep, ev)
    labels = compile_choices(p, v, width)
    amp = max(max(map(abs, values)) for values in raw_v)
    limits = [amp * sum(row) for row in raw_p]
    assert case["source_scales"] == limits
    optimums = reference_optima(labels, limits, keys, len(p), spec["tolerance_denominators"])
    baseline = [[i, min(keys, i + 2 * width), "bf16"] for i in range(0, keys, 2 * width)]
    assert case["baseline"] == costs([baseline] * len(p), spec)
    reported = [audit_path(baseline, i, labels, v, a, raw_v, t, 1, "exact")
                for i, (a, t) in enumerate(zip(raw_p, limits, strict=True))]
    assert reported == case["baseline_vs_capture"]
    counts = case["baseline"]
    for (menu, k, test), record in zip(product(spec["menus"], spec["tolerance_denominators"], ("signed", "exact")),
                                      case["plans"], strict=True):
        assert (menu, k, test) == (record["menu"], record["denominator"], record["evidence"])
        for optimization in ("individual", "shared"):
            item = record[optimization]
            paths = item["paths"]
            if optimization == "shared":
                assert len(paths) == len(p) and all(paths[0] == plan for plan in paths)
            for i, (path, a, budget) in enumerate(zip(paths, raw_p, limits, strict=True)):
                assert all(mode == "bf16" or mode in MENUS[menu] for _, _, mode in path)
                optimum_id = len(p) if optimization == "shared" else i
                assert len(path) == optimums[menu, k, test, optimum_id]
                exact = audit_path(path, i, labels, v, a, raw_v, budget, k, test)
                assert exact == item["error_vs_capture"][i]
            measured = costs(paths, spec)
            assert measured == item["costs"]
            key = f"{menu}/{k}/{test}/{optimization}"
            totals[key + "/capture_passes"] += sum(e*k <= v for e, v in zip(item["error_vs_capture"], limits, strict=True))
            totals[key + "/baseline_capture_passes"] += sum(e*k <= v for e, v in zip(reported, limits, strict=True))
            for name in measured:
                totals[key + "/" + name] += measured[name]
                totals[key + "/baseline_" + name] += counts[name]
            if optimization == "individual" and measured["issues"] < counts["issues"] and measured["rhs_panels"] > counts["rhs_panels"]:
                totals[key + "/rhs_overhead_heads"] += 1
                examples.setdefault(key, dict(head=case["head"], paths=paths, costs=measured, baseline=counts))
        if record["shared"]["costs"]["rhs_panels"] < record["individual"]["costs"]["rhs_panels"]:
            totals[f"{menu}/{k}/{test}/shared_reduces_catalog"] += 1
    totals["heads"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    samples = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))["cases"]
    counts, examples = Counter(), {}
    for (head, p, v, ep, ev), case in zip(heads(capture), samples, strict=True):
        assert case["head"] == head
        audit_head(case, p, v, ep, ev, spec, counts, examples)
    report = dict(counts=counts, examples=examples)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts": counts}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
