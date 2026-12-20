"""Certify a saved activation against subspaces of late weight gradients."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import gcd, lcm, sqrt
from pathlib import Path

from gradient_stripe_retention import (
    ARENA, COUNT, FULL, GROUPS, K, REPORTS, ROWS, STRIPES, TOLERANCE,
    enumerate_layouts, load_transfer, price,
)


PARENT = REPORTS / "2026-12-20-gradient-stripe-retention" / "result.json"
SIZE = ROWS * GROUPS


def gram(rows, dot):
    result = [[0] * len(rows) for _ in rows]
    for i, left in enumerate(rows):
        for j in range(i + 1):
            result[i][j] = result[j][i] = dot(left, rows[j])
    return result


def quadratic(matrix, vector):
    return sum(a * b * matrix[i][j] for i, a in enumerate(vector)
               for j, b in enumerate(vector) if a and b)


def primitive(vector):
    denominator = lcm(*(x.denominator for x in vector))
    integers = [int(x * denominator) for x in vector]
    divisor = gcd(*integers)
    assert divisor
    return [value // divisor for value in integers]


def exact_psd(matrix):
    """Fraction-free symmetric elimination with a replayable negative witness."""
    form = [list(row) for row in matrix]
    size = len(form)
    eliminated = []
    previous = 1

    def witness(vector):
        z = [Fraction(x) for x in vector]
        for k, pivot, cross in reversed(eliminated):
            z[k] = -sum(a * x for a, x in zip(cross, z[k + 1:], strict=True)) / pivot
        integers = primitive(z)
        assert quadratic(matrix, integers) < 0
        return integers

    for k in range(size):
        pivot = form[k][k]
        if pivot < 0:
            z = [0] * size
            z[k] = 1
            return witness(z)
        cross = form[k][k + 1:]
        if not pivot:
            if not any(cross):
                continue
            j = next(j for j in range(k + 1, size) if form[k][j])
            z = [0] * size
            z[j] = 1
            z[k] = (abs(form[j][j]) + 1) * (-1 if form[k][j] > 0 else 1)
            return witness(z)
        eliminated.append((k, pivot, cross))
        for i in range(k + 1, size):
            for j in range(k + 1, i + 1):
                divided, residue = divmod(pivot * form[i][j] - form[k][i] * form[k][j], previous)
                assert residue == 0
                form[i][j] = form[j][i] = divided
        previous = pivot
    return None


def check_elimination():
    assert exact_psd([[1, 2], [2, 4]]) is None
    assert exact_psd([[0, 0, 0], [0, 3, 3], [0, 3, 3]]) is None
    assert exact_psd([[4, 2, 0], [2, 1, 0], [0, 0, 1]]) is None
    assert exact_psd([[1, 2], [2, 3]]) is not None
    assert exact_psd([[0, 2], [2, 3]]) is not None
    assert exact_psd([[1, 1, 0], [1, 1, 3], [0, 3, 9]]) is not None


def blocks(mask):
    return tuple(i for i in range(STRIPES) if mask & (1 << i))


class Cohort:
    def __init__(self, source, error, raw_gradient, contrast_gradient, dot):
        self.source = source
        self.error = error
        self.ref = gram(source, dot)
        self.stripes = [gram([v[s * K:(s + 1) * K] for v in error], dot) for s in range(STRIPES)]
        def receiver(left, right):
            return [[dot(a, b) for b in right] for a in left]
        self.receivers = (receiver(raw_gradient, raw_gradient), receiver(raw_gradient, contrast_gradient),
                          receiver(contrast_gradient, contrast_gradient))

    def error_gram(self, layout, rows):
        flags = [sum(1 << s for s, m in enumerate(layout) if not m & (1 << (i // ROWS))) for i in rows]
        return [[sum(self.stripes[s][i][j] for s in blocks(fi & fj))
                 for j, fj in zip(rows, flags, strict=True)] for i, fi in zip(rows, flags, strict=True)]

    def margin(self, layout, rows):
        error = self.error_gram(layout, rows)
        return [[self.ref[i][j] - TOLERANCE**2 * error[a][b]
                 for b, j in enumerate(rows)] for a, i in enumerate(rows)]

    def counterexample(self, layout, rows, witness):
        exact = [sum(v * self.source[i][k] for i, v in zip(rows, witness, strict=True) if v)
                 for k in range(STRIPES * K)]
        error = [sum(v * self.error[i][k] for i, v in zip(rows, witness, strict=True)
                     if v and not layout[k // K] & (1 << (i // ROWS)))
                 for k in range(STRIPES * K)]
        denominator = sum(v * v for v in exact)
        numerator = sum(v * v for v in error)
        assert numerator * TOLERANCE**2 > denominator
        return dict(rows=rows, gradient=[str(v) for v in witness],
                    error_squared=str(numerator), reference_squared=str(denominator),
                    ratio=sqrt(numerator / denominator) if denominator else None)

    def spectrum_check(self, layout, rows):
        witness = exact_psd(self.margin(layout, rows))
        return dict(safe=True) if witness is None else dict(
            safe=False, witness=self.counterexample(layout, rows, witness))

    def group_check(self, g, pattern):
        rows = tuple(range(g * ROWS, (g + 1) * ROWS))
        layout = tuple(FULL if pattern & (1 << s) else 0 for s in range(STRIPES))
        return exact_psd(self.margin(layout, rows))

    def template_tables(self, supports):
        references = []
        tables = [[[] for _ in supports] for _ in range(STRIPES)]
        for position, groups in enumerate(supports):
            indices = [i for g in groups for i in range(g * ROWS, (g + 1) * ROWS)]
            ref = [sum(self.ref[i][j] * r[i][j] for i in indices for j in indices) for r in self.receivers]
            references.append(ref)
            for s, stripe in enumerate(self.stripes):
                terms = [[[sum(stripe[i][j] * r[i][j]
                               for i in range(a * ROWS, (a + 1) * ROWS)
                               for j in range(b * ROWS, (b + 1) * ROWS)) * TOLERANCE**2
                           for b in groups] for a in groups] for r in self.receivers]
                # Index the table by the compressed subset of this support.
                values = [(0, 0, 0)] * (1 << len(groups))
                global_to_local = tuple(
                    sum(1 << i for i, g in enumerate(groups) if mask & (1 << g)) for mask in range(COUNT))
                for mask in range(1, len(values)):
                    pivot = (mask & -mask).bit_length() - 1
                    prior = mask & (mask - 1)
                    members = [j for j in range(len(groups)) if prior & (1 << j)]
                    values[mask] = tuple(
                        values[prior][k] + m[pivot][pivot] +
                        sum(m[pivot][j] + m[j][pivot] for j in members)
                        for k, m in enumerate(terms)
                    )
                tables[s][position] = [values[global_to_local[FULL ^ mask]] for mask in range(COUNT)]
        return references, tables


def mixture_margin(layout, quality, support):
    references, tables = quality
    return tuple(ref - sum(tables[s][support][mask][coord] for s, mask in enumerate(layout))
                 for coord, ref in enumerate(references[support]))


def admits_mixture(layout, quality):
    return all(a >= 0 and c >= 0 and a * c >= b * b
               for a, b, c in (mixture_margin(layout, quality, i) for i in range(len(quality[0]))))


def mixture_count(layout, quality):
    return sum(a >= 0 and c >= 0 and a * c >= b * b
               for a, b, c in (mixture_margin(layout, quality, i) for i in range(len(quality[0]))))


def choose(layouts, cohort_quality, raw, compact):
    candidates = []
    for layout in layouts:
        if all(admits_mixture(layout, q) for q in cohort_quality):
            candidates.append(dict(layout=layout, **price(layout, raw, compact, False)))
    assert candidates
    return dict(legal=len(candidates),
                minimum=min(candidates, key=lambda a: (a["peak"], a["serial"], a["layout"])),
                fastest=min((c for c in candidates if c["peak"] <= ARENA),
                            key=lambda a: (a["serial"], a["peak"], a["layout"]), default=None))


def group_floor(cohorts, raw, compact):
    common = [set(range(1 << STRIPES)) for _ in range(GROUPS)]
    necessary = []
    exclusions = {}
    for c, cohort in enumerate(cohorts):
        counts = []
        for g in range(GROUPS):
            choices = []
            for pattern in range(1 << STRIPES):
                counterexample = cohort.group_check(g, pattern)
                if counterexample is None:
                    choices.append(pattern)
                elif (g, pattern) not in exclusions:
                    layout = tuple(FULL if pattern & (1 << s) else 0 for s in range(STRIPES))
                    rows = tuple(range(g * ROWS, (g + 1) * ROWS))
                    exclusions[g, pattern] = dict(cohort=c, group=g, pattern=pattern,
                                                   **cohort.counterexample(layout, rows, counterexample))
            common[g].intersection_update(choices)
            counts.append(min(pattern.bit_count() for pattern in choices))
        necessary.append(sum(counts))

    def bytes_for(needed):
        return needed * raw + (GROUPS * STRIPES - needed) * compact

    needed = sum(min(pattern.bit_count() for pattern in group) for group in common)
    return dict(patterns=[sorted(group) for group in common], exact_stripes=needed,
                durable_bytes=bytes_for(needed), cohort_exact_stripes=necessary,
                cohort_durable_bytes=[bytes_for(n) for n in necessary], exclusions=list(exclusions.values()))


def support_landing(support, possible, reveal, row_group_bytes):
    # The static support menu is known. Disclosing a particular support
    # lets the late reader skip the remaining groups without approximating
    # any retained row. The original source still feeds exact early FC2.
    live = peak = 0
    for g in range(GROUPS):
        if g == reveal:
            live = (support & ((1 << g) - 1)).bit_count() * row_group_bytes
        peak = max(peak, live + row_group_bytes)
        if (support if g >= reveal else possible) & (1 << g):
            live += row_group_bytes
    return peak


def sparse_release(supports, raw):
    codes = [sum(1 << i for i in groups) for groups in supports]
    all_possible = 0
    for support in codes:
        all_possible |= support
    assert all_possible == FULL
    curve = [max(support_landing(s, all_possible, r, raw * STRIPES) for s in codes)
             for r in range(GROUPS + 1)]
    return dict(worst_peak=curve, latest_reveal=max((r for r, p in enumerate(curve) if p <= ARENA),
                                                  default=None))


def greedy(cohorts, allowed, raw, compact):
    # This is an upper control for a safe layout, not a proof of minimum
    # bytes. All groups start exact. Try the local 4-row lower-bound
    # patterns, keeping any previously certified choices intact.
    layout = [FULL] * STRIPES
    tests = 0
    for g, choices in enumerate(allowed):
        for pattern in sorted(choices, key=lambda m: (m.bit_count(), m)):
            if pattern.bit_count() == STRIPES:
                break
            proposal = tuple((value & ~(1 << g)) if not pattern & (1 << stripe) else value
                             for stripe, value in enumerate(layout))
            tests += 1
            if all(exact_psd(c.margin(proposal, range(SIZE))) is None for c in cohorts):
                layout = list(proposal)
                break
    assert all(exact_psd(c.margin(layout, range(SIZE))) is None for c in cohorts)
    return dict(tests=tests, layout=layout, **price(layout, raw, compact, False))


def run():
    check_elimination()
    data = PARENT.read_bytes()
    parent = json.loads(data)
    transfer = load_transfer()
    release, _ = transfer.previous()
    shared, _ = release.previous()
    model = shared.load()
    offsets = parent["cohorts"]
    rows = [(offset + i * (transfer.ROW_COUNT - 1) // (transfer.SIZE - 1)) % transfer.ROW_COUNT
            for offset in offsets for i in range(transfer.SIZE)]
    assert rows == parent["protocol"]["selected"]
    matrix, source, bias, _, _ = model.captured(json.loads(model.PROTOCOL.read_text()), selected_rows=rows)
    cohorts = []
    for i in range(len(offsets)):
        inputs = source[i * SIZE:(i + 1) * SIZE]
        output = [[model.dot(w, row) + b for w, b in zip(matrix, bias, strict=True)] for row in inputs]
        cohorts.append(Cohort(inputs, [model.encoded(x, 8) for x in inputs], output,
                              [transfer.contrast_gradient(y) for y in output], model.dot))
    raw, compact = parent["raw"], parent["compact"]
    quality = [c.template_tables(shared.SUPPORTS) for c in cohorts]
    layouts = enumerate_layouts()

    fixed = {"row": parent["common"]["row"]["minimum"]["layout"],
             "stripe": parent["common"]["stripe"]["minimum"]["layout"], "exact": (FULL,) * STRIPES}
    results = {}
    supports = [tuple(i for g in support for i in range(g * ROWS, (g + 1) * ROWS))
                for support in shared.SUPPORTS]
    assert supports[-1] == tuple(range(SIZE))
    for label, allocation in fixed.items():
        results[label] = dict(layout=allocation,
                              unrestricted=[c.spectrum_check(allocation, supports[-1]) for c in cohorts],
                              sparse=[sum(exact_psd(c.margin(allocation, s)) is None for s in supports[:-1])
                                      for c in cohorts],
                              template_count=[mixture_count(allocation, q) for q in quality])

    floor = group_floor(cohorts[1:], raw, compact)
    unrestricted = greedy(cohorts[1:], floor["patterns"], raw, compact)
    fitted = choose(layouts, quality[:1], raw, compact)
    held = choose(layouts, quality[1:], raw, compact)
    frozen = [mixture_count(fitted["minimum"]["layout"], q) for q in quality[1:]]
    return dict(status="complete", parent_sha256=sha256(data).hexdigest(),
                cohorts=offsets, layouts=results, group_floor=floor,
                certified_unrestricted=unrestricted, template_fit=fitted,
                template_fit_held=frozen, template_common=held,
                sparse_disclosure=sparse_release(shared.SUPPORTS[:-1], raw),
                dense_disclosure=sparse_release(shared.SUPPORTS, raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    for mode in ("group_floor", "certified_unrestricted", "template_fit", "template_fit_held", "template_common"):
        print(mode, json.dumps(evidence[mode], sort_keys=True))


if __name__ == "__main__":
    main()
