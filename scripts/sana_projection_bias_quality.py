"""Test centered attention through an explicit output projection and BF16 join."""

from collections import Counter
import json
from math import fsum, ldexp
from random import Random

from attention_value_certificate import PROTOCOL, heads
from centered_attention_values import code_scores, distance
from sana_linear_head_quality import CHANNELS, EPSILON, bf16, dot, f32, fdot, fp8, score_fixture


def layer(width, seed):
    rng = Random(seed)
    weights = [[rng.randrange(-9, 10) / 128 for _ in range(width)] for _ in range(32)]
    bias = [rng.randrange(-8, 9) / 32 for _ in weights]
    gates = [rng.randrange(-16, 17) / 8 for _ in weights]
    skip = [rng.randrange(-8, 9) / 64 for _ in weights]
    return weights, bias, gates, skip


def affine(row, weights, bias):
    return [f32(fdot(row, w) + b) for w, b in zip(weights, bias, strict=True)]


def joined(row, gates, skip):
    return [bf16(bf16(value * g) + s) for value, g, s in zip(row, gates, skip, strict=True)]


def materialize(numer, mass, center, eps):
    divisor = f32(mass + eps)
    factor = f32(mass / divisor)
    return [bf16(f32(f32(value / divisor) + f32(c * factor))) for value, c in zip(numer, center, strict=True)]


def centered_input(numer, mass, center, eps):
    divisor = f32(mass + eps)
    factor = f32(eps / divisor)
    return [bf16(f32(f32(value / divisor) - f32(c * factor))) for value, c in zip(numer, center, strict=True)]


def capture_heads(kind, instance):
    result = []
    for h in range(4):
        _, _, _, queries, keys, values = score_fixture(kind, 4 + instance * 4 + h, return_operands=True)
        a = [[fdot(key, val) for key in keys] for val in values]
        b = [fdot(key, [1.0] * len(key)) for key in keys]
        pivot = max(range(CHANNELS), key=b.__getitem__)
        # Round the pivot at its creation; all fallback and narrow packets
        # subsequently reconstruct exactly the same declared center.
        c = [bf16(col[pivot] / b[pivot]) if b[pivot] else 0.0 for col in a]
        r = [[f32(value - f32(center * mass)) for value, mass in zip(col, b, strict=True)]
             for col, center in zip(a, c, strict=True)]
        qa, qb = code_scores(r, b, "fp8_separate_scales")
        result.append((a, b, c, r, qa, qb, queries))
    return result


def scalar_control():
    c = [1.0, -1.0]
    m = [EPSILON / 4, EPSILON * 4]
    factors = [n / (n + EPSILON) for n in m]
    exact = dot(c, factors)
    naive = sum(c)
    assert exact != naive
    return dict(projected_center=naive, corrected=exact, residual=abs(exact - naive))


def evaluate_group(kind, instance):
    captured = capture_heads(kind, instance)
    centers = [head[2] for head in captured]
    center = [x for c in centers for x in c]
    weights, bias, gates, skip = layer(len(center), 919 + instance)
    bias_folded = affine(center, weights, bias)
    counts = Counter()
    projected_centers = [[dot(c, w[h * CHANNELS:(h + 1) * CHANNELS]) for w in weights]
                         for h, c in enumerate(centers)]
    center_norms = [max(map(abs, row)) for row in projected_centers]
    cheap_norms = [max(map(abs, c)) * max(fsum(map(abs, w[h * CHANNELS:(h + 1) * CHANNELS])) for w in weights)
                   for h, c in enumerate(centers)]

    def compare(real, candidate, tolerance, name):
        counts[name + "/same"] += real == candidate
        counts[name + "/pass"] += distance(real, candidate) <= tolerance

    for idx in range(len(captured[0][-1])):
        original, direct, folded, omit_mass, invalid, masses = [], [], [], [], [], []
        real_direct, real_folded, real_omit = [], [], []
        for h, (a, b, c, r, qa, qb, queries) in enumerate(captured):
            q = queries[idx]
            wide_mass = fdot(q, b)
            ref = materialize([fdot(q, col) for col in a], wide_mass, [0.0] * CHANNELS, EPSILON)
            original.extend(ref)
            # Fixed mixed control, so fallback is present without oracle picking.
            picked_wide = (h + idx) % 3 == 0
            qq, ca, cb = (q, r, b) if picked_wide else (fp8(q), qa, qb)
            mass = fdot(qq, cb)
            sums = [fdot(qq, col) for col in ca]
            masses.append(mass)
            denom = mass + EPSILON
            real_direct.extend((v + cj * mass) / denom for v, cj in zip(sums, c, strict=True))
            real_folded.extend((v - cj * EPSILON) / denom for v, cj in zip(sums, c, strict=True))
            real_omit.extend(v / denom for v in sums)
            direct.extend(materialize(sums, mass, c, EPSILON))
            residual = centered_input(sums, mass, c, EPSILON)
            folded.extend(residual)
            invalid.extend(ref if picked_wide else residual)
            omit_mass.extend(bf16(value / f32(mass + EPSILON)) for value in sums)

        ref_project = affine(original, weights, bias)
        direct_project = affine(direct, weights, bias)
        fold_project = affine(folded, weights, bias_folded)
        omitted = affine(omit_mass, weights, bias_folded)
        join_ref = joined(ref_project, gates, skip)
        tolerance = max(map(abs, join_ref)) / 128
        compare(join_ref, joined(direct_project, gates, skip), tolerance, "direct_ref")
        compare(join_ref, joined(fold_project, gates, skip), tolerance, "fold_ref")
        compare(join_ref, joined(omitted, gates, skip), tolerance, "omit_mass_ref")
        compare(joined(direct_project, gates, skip), joined(fold_project, gates, skip), tolerance, "fold_direct")
        compare(join_ref, joined(affine(invalid, weights, bias_folded), gates, skip), tolerance, "invalid_ref")
        counts["rows"] += 1
        counts["fold_direct_proj/pass"] += (
            distance(fold_project, direct_project) <= max(map(abs, direct_project)) / 128
        )
        bound = sum(norm * EPSILON / (mass + EPSILON) for norm, mass in zip(center_norms, masses, strict=True))
        counts["omitted_real_bound_pass"] += bound <= tolerance
        cheap_bound = sum(norm * EPSILON / (mass + EPSILON) for norm, mass in zip(cheap_norms, masses, strict=True))
        assert cheap_bound + 1e-14 >= bound
        counts["omitted_cheap_bound_pass"] += cheap_bound <= tolerance
        # The represented arithmetic and the staged BF16 computation have
        # separate checks. Test the exact-mass identity and the omission bound.
        for w in weights:
            expected = dot(real_direct, w)
            projected = dot(real_folded, w) + dot(center, w)
            naive = dot(real_omit, w) + dot(center, w)
            assert abs(expected - projected) <= 1e-13
            assert abs(expected - naive) <= bound + 1e-13
    return counts


def archive_control():
    counts = Counter()
    for _, p, v, ep, ev in heads(json.loads(PROTOCOL.read_bytes())):
        values = [[ldexp(x, ev) for x in col] for col in zip(*v, strict=True)]
        center = [bf16(fsum(col) / len(col)) for col in values]
        centered = [fp8([x - c for x in col]) for col, c in zip(values, center, strict=True)]
        weights, bias, gates, skip = layer(len(center), 547)
        new_bias = affine(center, weights, bias)
        for prow in p:
            q = fp8([ldexp(x, ep) for x in prow])
            m = fdot(q, [1.0] * len(q))
            sums = [fdot(q, col) for col in centered]
            # Use the same normalized (quantized) mass in both routes.
            explicit = materialize(sums, m, center, 0.0)
            folded = centered_input(sums, m, center, 0.0)
            chosen = joined(affine(explicit, weights, bias), gates, skip)
            alternative = joined(affine(folded, weights, new_bias), gates, skip)
            delta = distance(chosen, alternative)
            counts["same"] += delta == 0
            counts["relative_inf_pass"] += delta <= max(map(abs, chosen)) / 128
            counts["rows"] += 1
    assert counts["rows"] == 48
    return counts


def quality():
    results = {}
    for kind in ("smooth", "balanced", "outlier", "small_denominator"):
        total = Counter()
        for case in range(3):
            total.update(evaluate_group(kind, case))
        results[kind] = total
    return dict(controlled=results, archived_pv=archive_control(), scalar=scalar_control())
