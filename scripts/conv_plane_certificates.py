"""Select Winograd plane precision under a common spatial error contract."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

from banked_compact_observer import while_live
from bf16_common_lattice import grouped
from compact_observer_feeder import peak
from conv_bank_deadlines import requests
from conv_budgeted_issues import AT, BT, UNIT, blocks, weights
from conv_finite_format import (
    PRODUCT_UNIT, accumulation_bounds, calendar, exact_receive, ordered_sum,
    rn, rounded_receive, rounding_radius, signed_bounds, three_limbs, transform,
)
from conv_lattice_promotion import raw_integer, source_arrays
from conv_receiver_energy import dot


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-plane-certificates-20261216/protocol.json"
METRICS = ("realized", "whole", "grouped", "relu")
RECEIVERS = (*METRICS, "contrast")
PRECISION = ((2, 512), (6, 1536))


class Value(NamedTuple):
    actual: int
    whole: tuple
    grouped: tuple
    magnitude: int


def rounded(value):
    return rn(value, 24, -149, PRODUCT_UNIT)


def affine(values, coefficients):
    lower = upper = 0
    for (lo, hi), factor in zip(values, coefficients, strict=True):
        if factor >= 0:
            lower += factor * lo
            upper += factor * hi
        else:
            lower += factor * hi
            upper += factor * lo
    return lower, upper


def broaden(box, radius):
    return box[0] - radius, box[1] + radius


def norm(box):
    return max(abs(box[0]), abs(box[1]))


def planes(words, filters, outputs, group):
    fp32 = lambda v: rn(v, 24, -149, UNIT)
    source = [[raw_integer(value) << 15 for value in w] for w in source_arrays(words)]
    wide_rows = list(zip(*(transform(tile, BT, fp32, fp32) for tile in source), strict=True))
    result, reference = [], []
    for (row, kernel, _), wide in zip(blocks(words, filters, outputs, "winograd"), wide_rows, strict=True):
        narrow = [rn(value, 8, -133, UNIT) for value in row]
        ref = [dot(row, weight) for weight in kernel]
        reference.append(ref)
        modes = []
        for variant, values in enumerate((narrow, wide)):
            if variant:
                limbs = [three_limbs(value) for value in values]
                assert all(parts is not None and sum(parts) == value for value, parts in zip(values, limbs, strict=True))
                decoded = list(zip(*limbs, strict=True))
            else:
                decoded = [values]
            fragments = [(words[i:i + 128], i) for words in decoded for i in (0, 128)]
            residual = [value - original for value, original in zip(values, row, strict=True)]
            entries = []
            for w, ideal in zip(kernel, ref, strict=True):
                partials = [dot(piece, w[i:i + 128]) for piece, i in fragments]
                l1_bounds = [sum(map(abs, piece)) * max(map(abs, w[i:i + 128])) for piece, i in fragments]
                magnitude, radius = accumulation_bounds(l1_bounds)
                actual = ordered_sum(partials, rounded)
                whole = signed_bounds(w, residual)
                boxes = [signed_bounds(w[i:i + group], residual[i:i + group]) for i in range(0, len(w), group)]
                tight = tuple(map(sum, zip(*boxes, strict=True)))
                assert whole[0] <= tight[0] <= actual - ideal + radius
                assert actual - ideal - radius <= tight[1] <= whole[1]
                assert abs(actual) <= magnitude
                entries.append(Value(actual, broaden(whole, radius), broaden(tight, radius), magnitude))
            modes.append(entries)
        result.append(modes)
    return result, [exact_receive("winograd", values) for values in zip(*reference, strict=True)]


def combine(values, coefficients):
    actual = rounded(dot([value.actual for value in values], coefficients))
    magnitude = sum(abs(c) * val.magnitude for c, val in zip(coefficients, values, strict=True))
    radius = rounding_radius(magnitude)
    whole = broaden(affine([val.whole for val in values], coefficients), radius)
    grouped_box = broaden(affine([val.grouped for val in values], coefficients), radius)
    return Value(actual, whole, grouped_box, magnitude + radius)


def columns(options):
    def decode(column, mask):
        selected = [options[4 * y + column][(mask >> y) & 1] for y in range(4)]
        return [combine(values, basis) for values in zip(*selected, strict=True) for basis in AT]

    return [[decode(column, nibble) for nibble in range(16)] for column in range(4)]


def sided(columns_states, reference, side):
    coefficients = AT[side]
    result = []
    for index, terms in enumerate(zip(*columns_states, strict=True)):
        value = combine(terms, coefficients)
        ref = reference[index // 2][2 * (index % 2) + side]
        error = value.actual - ref
        assert value.whole[0] <= value.grouped[0] <= error <= value.grouped[1] <= value.whole[1]
        result.append((error, norm(value.whole), norm(value.grouped), abs(max(0, ref) - max(0, value.actual))))
    by_kind = tuple(zip(*result, strict=True))
    return tuple(max(map(abs, values)) for values in by_kind), by_kind[0]


def side_tables(states, reference):
    for one, two in product(range(16), repeat=2):
        middle = [states[1][one], states[2][two]]
        ignored = middle[0]
        left = [sided([state, *middle, ignored], reference, 0) for state in states[0]]
        right = [sided([ignored, *middle, state], reference, 1) for state in states[3]]
        yield one, two, left, right


def key(mask):
    return mask.bit_count(), mask


def score(rows, criterion, budget):
    return min((i for i, record in enumerate(rows) if record[0][criterion] <= budget), key=key, default=None)


def choose(tables, budgets):
    """Solve the minimum-promotion assignment conditional on the overlap."""
    choices = {metric: [None] * len(budgets) for metric in METRICS}
    for one, two, left, right in tables:
        for measure, metric in enumerate(METRICS):
            winners = choices[metric]
            for i, budget in enumerate(budgets):
                l_choice, r_choice = score(left, measure, budget), score(right, measure, budget)
                if l_choice is None or r_choice is None:
                    continue
                mask = l_choice | one << 4 | two << 8 | r_choice << 12
                if winners[i] is None or key(mask) < key(winners[i]):
                    winners[i] = mask
    return choices


def contrast_choices(tables, budgets):
    """The two conditional sides now also have a vector-compatibility constraint."""
    choices = [None] * len(budgets)
    for one, two, left, right in tables:
        for (i, (_, l_error)), (j, (_, r_error)) in product(enumerate(left), enumerate(right)):
            magnitude = max(abs(a - b) for a, b in zip(l_error, r_error, strict=True))
            mask = i | one << 4 | two << 8 | j << 12
            for at, limit in enumerate(budgets):
                old = choices[at]
                if magnitude <= limit and (old is None or key(mask) < key(old)):
                    choices[at] = mask
    return choices


def evaluate(states, reference, mask):
    terms = [col[(mask >> (i * 4)) & 15] for i, col in enumerate(states)]
    a, left = sided(terms, reference, 0)
    b, right = sided(terms, reference, 1)
    contrast = max(abs(l - r) for l, r in zip(left, right, strict=True))
    return (*map(max, zip(a, b, strict=True)), contrast)


def ranked_prefix(options, states, reference, budgets):
    by_risk = []
    for index, (small, big) in enumerate(options):
        row, col = divmod(index, 4)
        fanout = sum(abs(a[row] * b[col]) for a, b in product(AT, repeat=2))
        estimated_gain = (max(norm(l.grouped) for l in small) - max(norm(h.grouped) for h in big)) * fanout
        by_risk.append((-estimated_gain, 4 * col + row))
    mask, candidates = 0, [0]
    for _, index in sorted(by_risk):
        mask |= 1 << index
        candidates.append(mask)
    results = [evaluate(states, reference, mask)[2] for mask in candidates]
    return [next((mask for mask, bound in zip(candidates, results, strict=True) if bound <= budget), None)
            for budget in budgets]


def numeric(source, denominators, group):
    source.update(position_starts=[[0, 0], [0, 2]], patch_limit=1)
    checked = 0
    for archive in source["archives"]:
        patches = [[(lo >> 16, hi >> 16) for lo, hi in words]
                   for key, words in grouped(archive, source) if key[5] == 0]
        left, right = map(source_arrays, patches)
        assert all(a[4*y+2:4*y+4] == b[4*y:4*y+2]
                   for a, b in zip(left, right, strict=True) for y in range(4))
        for family in source["weight_families"]:
            outputs = source["active_outputs"]
            filters = weights(len(left), outputs, family)
            tile_answers = []
            for words in patches:
                options, ref = planes(words, filters, outputs, group)
                states = columns(options)
                amplitude = max(max(abs(x) for row in ref for x in row), 1 << -PRODUCT_UNIT)
                budgets = [amplitude // denominator for denominator in denominators]
                tables = list(side_tables(states, ref))
                answers = choose(tables, budgets)
                answers["contrast"] = contrast_choices(tables, budgets)
                answers["ranked"] = ranked_prefix(options, states, ref, budgets)
                tested = {0, 65535, 23130, 3855, 61680, *(m for masks in answers.values() for m in masks if m is not None)}
                for mask in tested:
                    picked = [variants[(mask >> (4 * (i % 4) + i // 4)) & 1] for i, variants in enumerate(options)]
                    result = [rounded_receive("winograd", vals) for vals in
                              zip(*([x.actual for x in plane] for plane in picked), strict=True)]
                    actual = max(abs(a - b) for r, s in zip(result, ref, strict=True) for a, b in zip(r, s, strict=True))
                    errors = [[a - b for a, b in zip(r, s, strict=True)] for r, s in zip(result, ref, strict=True)]
                    contrast = max(abs(row[i] - row[i + 1]) for row in errors for i in (0, 2))
                    metrics = evaluate(states, ref, mask)
                    assert actual == metrics[0] and contrast == metrics[-1]
                    checked += 1
                for label, masks in answers.items():
                    metric = RECEIVERS.index("grouped" if label == "ranked" else label)
                    assert all(mask is None or evaluate(states, ref, mask)[metric] <= budget
                               for mask, budget in zip(masks, budgets, strict=True))
                for modes in zip(*(answers[k] for k in ("realized", "grouped", "whole")), strict=True):
                    values = [17 if m is None else key(m)[0] for m in modes]
                    assert values == sorted(values)
                if not tile_answers and family == source["weight_families"][0]:
                    checked += brute_control(tables, budgets, answers)
                discord = []
                for i, budget in enumerate(budgets):
                    direct = answers["realized"][i]
                    coupled = answers["contrast"][i]
                    discord.append([direct is not None and evaluate(states, ref, direct)[-1] > budget,
                                    coupled is not None and evaluate(states, ref, coupled)[0] > budget])
                tile_answers.append(dict(answers=answers, endpoints=[evaluate(states, ref, m) for m in (0, 65535)],
                                         budgets=budgets, receiver_disagreement=discord))
            yield dict(label=[archive[0], family], tiles=tile_answers, checks=checked)
            checked = 0


def brute_control(tables, budgets, answers):
    """Cross product against independent conditional endpoint minimization."""
    optimum = {m: [None] * len(budgets) for m in METRICS}
    n = 0
    for one, two, left, right in tables:
        for l, r in product(range(16), repeat=2):
            n += 1
            mask = l | one << 4 | two << 8 | r << 12
            for j, mode in enumerate(METRICS):
                error = max(left[l][0][j], right[r][0][j])
                for i, budget in enumerate(budgets):
                    old = optimum[mode][i]
                    if error <= budget and (old is None or key(mask) < key(old)):
                        optimum[mode][i] = mask
    assert optimum == {m: answers[m] for m in METRICS}
    assert n == 65536
    return n


def placement(profile, masks, latency, rules, gap, method, lag, descriptor_bytes):
    planes_per_tile = 16
    ready = [stamp + latency - 4 for stamp in profile["ready"]]
    decisions = [ready[15] + lag, ready[31] + lag]
    retired = dict(profile["last"])
    hold = []
    if method == "recompute":
        lanes = rules["reduction_words"]
        uses = requests(6, lanes, lanes, "winograd")
        previous = ready[-1]
        replay = []
        for tile in range(2):
            capture = max(previous, decisions[tile])
            for i in range(planes_per_tile):
                source_time = capture + i * gap
                for word in next(uses):
                    retired[word] = max(retired[word], source_time)
                replay.append(source_time + latency)
            previous = replay[-1] + gap
    else:
        replay = ready
    if method != "known":
        for index, timestamp in enumerate(ready):
            decision = decisions[index // planes_per_tile]
            hold.append((timestamp, decision, descriptor_bytes))
            if method == "stash":
                hold.append((timestamp, decision, 2048))
    hold.extend((tick + 1, retired[word], rules["word_bytes"])
                for word, tick in profile["cache_reads"].items())
    issue = returns = output = count = ingress = 0
    for index, timestamp in enumerate(replay):
        tile, plane = divmod(index, planes_per_tile)
        high = (masks[tile] >> (4 * (plane % 4) + plane // 4)) & 1
        issues, size = PRECISION[high]
        visible = max(timestamp, decisions[tile]) if method == "stash" else timestamp
        start = max(issue, visible)
        issue = start + issues
        for i in range(issues):
            returns = max(returns, start + i + 1) + 1
        hold.append((visible, issue, size))
        count += issues
        ingress += size
        if plane == planes_per_tile - 1:
            output = max(output, returns) + 16
    return dict(finish=output, peak=peak(hold), issues=count, ingress_bytes=ingress)


def timing(spec, finite, bank, cohorts, baseline):
    candidates = {(tuple(row["label"]), row["cap"], row["denominator"], row["profile"]): row
                  for row in baseline["matched"]}
    policies = [(kind, "known", 0) for kind in ("realized", "whole", "grouped", "ranked")]
    policies += [("ranked", method, lag) for method, lag in product(("stash", "recompute"), spec["selector_lags"])]
    bank_profiles = {}
    result = []
    for key, base in enumerate(baseline["profiles"]):
        setting = tuple(base["setting"])
        latency = base["latency"]
        if setting not in bank_profiles:
            bank_profiles[setting] = {gap: while_live(bank, (*setting, gap), "winograd")
                                      for gap in finite["preparation_gaps"]}
        profiles = {gap: value for gap, value in bank_profiles[setting].items() if value is not None}

        @lru_cache(maxsize=None)
        def locate(mask, method, lag, gap):
            return placement(profiles[gap], mask, latency, bank, gap, method, lag, spec["descriptor_bytes_per_plane"])

        for gap, profile in profiles.items():
            for mode, mask, width in (("fused-bf16", 0, 16), ("fp32-three-limb", 65535, 48)):
                current = locate((mask, mask), "known", 0, gap)
                old = base["by_gap"][str(gap)][mode]
                assert all(current[field] == old[field] for field in ("peak", "finish", "issues", "ingress_bytes"))
                assert old == calendar(profile, "winograd", width, PRECISION[int(mask != 0)][0], latency, bank)
        for cohort, (tol_idx, tol), cap in product(cohorts, enumerate(finite["tolerance_denominators"]), finite["cache_budgets"]):
            label = cohort["label"]
            mate = candidates[tuple(label), cap, tol, key]
            best_established = min((finish for finish in mate["fastest"].values() if finish is not None), default=None)
            row = dict(profile=key, label=label, tolerance=tol, cap=cap, im2col=mate["fastest"]["im2col"],
                       static=best_established, static_cert=min((v[0] for v in mate["certified"].values()), default=None),
                       variants={})
            for kind, method, lag in policies:
                masks = tuple(t["answers"][kind][tol_idx] for t in cohort["tiles"])
                if None in masks:
                    continue
                feasible = [(record["finish"], record["peak"], gap, record)
                            for gap in profiles if (record := locate(masks, method, lag, gap))["peak"] <= cap]
                if feasible:
                    _, _, gap, record = min(feasible)
                    row["variants"][f"{kind}/{method}/{lag}"] = dict(**record, gap=gap, masks=masks)
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    finite = json.loads((ROOT / spec["finite_protocol"]).read_bytes())
    source, bank = (json.loads((ROOT / finite[name]).read_bytes()) for name in ("source_protocol", "bank_protocol"))
    with ZipFile(ROOT / spec["finite_evidence"]) as archive:
        previous = json.loads(gzip.decompress(archive.read("cases.json.gz")))
    cohorts = list(numeric(source, finite["tolerance_denominators"], spec["lanes_per_group"]))
    for old, new in zip(previous["cohorts"], cohorts, strict=True):
        assert old["label"] == new["label"]
        for index, tile in enumerate(new["tiles"]):
            assert all(tile["endpoints"][width][0] == old["modes"][mode][index]["actual"]
                       for width, mode in enumerate(("fused-bf16", "fp32-three-limb")))
    matched = timing(spec, finite, bank, cohorts, previous)
    outcomes = Counter()
    for row in matched:
        for mode, calendar_result in row["variants"].items():
            win = calendar_result["finish"]
            outcomes[mode, "fits"] += 1
            for ref in ("im2col", "static", "static_cert"):
                old = row[ref]
                outcomes[mode, f"vs {ref}", "absent" if old is None else
                         "faster" if win < old else "equal" if win == old else "slower"] += 1
    target.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=cohorts, matched=matched,
                  outcomes={"/".join(k): value for k, value in outcomes.items()})
    (target / "cases.json.gz").write_bytes(gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))
    print(dict(cohorts=len(cohorts), matched=len(matched), controls=sum(t["checks"] for t in cohorts),
               outcomes=report["outcomes"]), flush=True)


if __name__ == "__main__":
    main()
