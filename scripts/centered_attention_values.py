"""Compare encoded centered numerators with direct coding at the quotient."""

from collections import Counter
import json
from math import fsum, ldexp

from attention_value_certificate import PROTOCOL, heads
from sana_linear_head_quality import (
    CHANNELS, EPSILON, FLOAT, WORD, bf16, centered_bound, centered_observer, dot, error_bound,
    f32, fdot, fp8, score_fixture, score_observer,
)


MODES = (
    "bf16",
    "fp8_joint",
    "fp8_separate_scales",
    "fp8_column_scales",
    "fp8_pivot_joint",
    "fp8_pivot_separate_scales",
    "fp8_vmean_separate_scales",
    "fp8_pivot_wide_denominator",
)


def code_scores(a, b, mode):
    if mode == "bf16":
        return [list(map(bf16, col)) for col in a], list(map(bf16, b))
    if mode.endswith("_joint"):
        packet = fp8([x for col in (*a, b) for x in col])
        *columns, denominator = [packet[i:i + CHANNELS] for i in range(0, len(packet), CHANNELS)]
    elif mode.endswith("_column_scales"):
        columns, denominator = [fp8(col) for col in a], fp8(b)
    else:
        packet = fp8([x for col in a for x in col])
        columns = [packet[i:i + CHANNELS] for i in range(0, len(packet), CHANNELS)]
        denominator = fp8(b)
    return columns, denominator


def centered_scores(a, b, keys, values, mode, finite):
    if "_vmean_" in mode:
        center = [f32(fsum(col) / len(col)) if finite else fsum(col) / len(col) for col in values]
        reduced = []
        for col, c in zip(values, center, strict=True):
            shifted = [f32(x - c) if finite else x - c for x in col]
            reduced.append([(fdot if finite else dot)(key, shifted) for key in keys])
        return reduced, center
    if "_pivot_" in mode:
        index = max(range(CHANNELS), key=b.__getitem__)
        centers = [col[index] / b[index] if b[index] else 0.0 for col in a]
        if finite:
            centers = list(map(f32, centers))
            return [[f32(x - f32(c * bi)) for x, bi in zip(col, b, strict=True)]
                    for col, c in zip(a, centers, strict=True)], centers
        return [[x - c * bi for x, bi in zip(col, b, strict=True)]
                for col, c in zip(a, centers, strict=True)], centers
    return a, [0.0] * len(a)


def output(numerator, mass, centers, finite, eps):
    if finite:
        denom = f32(mass + eps)
        factor = f32(mass / denom)
        return [f32(f32(value / denom) + f32(c * factor))
                for value, c in zip(numerator, centers, strict=True)]
    denom = mass + eps
    return [value / denom + c * (mass / denom)
            for value, c in zip(numerator, centers, strict=True)]


def distance(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def outward(value):
    """Bracket a nonnegative mass with the BF16 cell below it."""
    rounded = bf16(value)
    word, = WORD.unpack(FLOAT.pack(rounded))
    if rounded > value:
        word -= 1 << 16
    lo, = FLOAT.unpack(WORD.pack(word))
    hi, = FLOAT.unpack(WORD.pack(word + (1 << 16)))
    assert lo <= value <= hi
    return lo, hi


def forwarded_bound(observer, q, qq, b, qb):
    (record,), _, pivot = observer
    _, _, magnitude, error_a, peak_b, error_b, _, _ = record
    raw_lower, raw_upper = outward(fsum(q))
    narrow_lower, narrow_upper = outward(fsum(qq))
    _, delta = outward(fsum(abs(a - c) for a, c in zip(q, qq, strict=True)))
    # Whole-head summaries drop any support-conditioned minima. The producer
    # sends the lower raw/narrow mass cells and the upward Q error.
    d = EPSILON + raw_lower * min(b)
    dq = EPSILON + narrow_lower * min(qb)
    delta_n = delta * magnitude + narrow_upper * error_a
    delta_d = delta * peak_b + narrow_upper * error_b
    centered = (raw_upper * magnitude + EPSILON * pivot) / d
    return (delta_n + centered * delta_d) / dq


def assess_family(kind, first_seed):
    cases = Counter()
    for seed in range(first_seed, first_seed + 4):
        a, b, radius, queries, keys, values = score_fixture(kind, seed, return_operands=True)
        a_f = [[fdot(key, col) for key in keys] for col in values]
        b_f = [fdot(key, [1.0] * len(key)) for key in keys]
        exact = [output([dot(q, col) for col in a], dot(q, b), [0] * CHANNELS, False, EPSILON) for q in queries]
        finite = [output([fdot(q, col) for col in a_f], fdot(q, b_f), [0] * CHANNELS, True, EPSILON) for q in queries]
        limit = radius / 128
        for mode in MODES:
            r, center = centered_scores(a, b, keys, values, mode, finite=False)
            r_f, center_f = centered_scores(a_f, b_f, keys, values, mode, finite=True)
            qr, qb = code_scores(r, b, mode)
            qr_f, qb_f = code_scores(r_f, b_f, mode)
            original = [[x - c * bi for x, bi in zip(col, b, strict=True)]
                        for col, c in zip(a, center, strict=True)]
            rebuilt = [[x + c * bi for x, bi in zip(col, qb, strict=True)]
                       for col, c in zip(qr, center, strict=True)]
            wide_denom = mode.endswith("wide_denominator")
            observer = (score_observer(original, b, qr, b, 8) if wide_denom
                        else centered_observer(a, b, rebuilt, qb, 8))
            uncentered = score_observer(a, b, rebuilt, qb, 8) if not wide_denom else None
            forwarded = centered_observer(a, b, rebuilt, qb, CHANNELS) if not wide_denom else None
            passes = 0
            proved = 0
            for q, ref, ref_f in zip(queries, exact, finite, strict=True):
                qq = list(map(bf16, q)) if mode == "bf16" else fp8(q)
                mass = dot(q, b) if wide_denom else dot(qq, qb)
                real = output([dot(qq, col) for col in qr], mass, center, False, EPSILON)
                mass_f = fdot(q, b_f) if wide_denom else fdot(qq, qb_f)
                reduced = output([fdot(qq, col) for col in qr_f], mass_f, center_f, True, EPSILON)
                if wide_denom:
                    bound = error_bound(observer, q, qq, 0.0, mass + EPSILON, True)
                else:
                    bound = min(centered_bound(observer, q, qq),
                                error_bound(uncentered, q, qq, radius, mass + EPSILON, False))
                err = distance(real, ref)
                assert err <= bound + radius * 2e-15
                if forwarded is not None:
                    early = forwarded_bound(forwarded, q, qq, b, qb)
                    assert err <= early + radius * 2e-15
                    cases[mode + "/forwarded_proved"] += early <= limit
                    cases[mode + "/forwarded_finite_violation"] += (
                        early <= limit and distance(reduced, ref_f) > limit
                    )
                cases[mode + "/passing"] += err <= limit
                cases[mode + "/passing_finite"] += distance(reduced, ref_f) <= limit
                cases[mode + "/proved"] += bound <= limit
                cases[mode + "/proved_finite_violation"] += bound <= limit and distance(reduced, ref_f) > limit
                passes += err <= limit
                proved += bound <= limit
            cases[mode + "/head_passing"] += passes == len(queries)
            cases[mode + "/head_proved"] += proved == len(queries)
    return cases


def archive_control():
    spec = json.loads(PROTOCOL.read_bytes())
    totals = {}
    deltas = []
    for (resolution, call, head), p, v, ep, ev in heads(spec):
        counts = totals.setdefault(resolution, Counter())
        scale_p = ldexp(1.0, ep)
        scale_v = ldexp(1.0, ev)
        values = [[x * scale_v for x in col] for col in zip(*v, strict=True)]
        mean = [fsum(col) / len(col) for col in values]
        radius = max(abs(x) for col in values for x in col)
        packed = {
            "direct_head": [None, []],
            "center_head": [mean, []],
            "direct_channel": [None, []],
            "center_channel": [mean, []],
        }
        for label, (center, _) in packed.items():
            inp = values if center is None else [[x - c for x in col] for col, c in zip(values, center, strict=True)]
            if label.endswith("_head"):
                packet = fp8([x for col in inp for x in col])
                coded = [packet[i:i + len(v)] for i in range(0, len(packet), len(v))]
            else:
                coded = [fp8(col) for col in inp]
            packed[label][1] = coded
        for i, p_row in enumerate(p):
            q = [x * scale_p for x in p_row]
            qq = fp8(q)
            ref = output([dot(q, col) for col in values], fsum(q), [0] * len(values), False, 0.0)
            errors = {}
            for label, (centers, coded) in packed.items():
                for restore_mass in ("known", "quantized"):
                    mass = fsum(q) if restore_mass == "known" else fsum(qq)
                    # In this controlled normalization contract the correction
                    # follows the mass used by the coded numerator (even when
                    # the true original normalizer is retained).
                    numerators = [dot(qq, col) for col in coded]
                    if centers is not None:
                        numerators = [u + c * fsum(qq) for u, c in zip(numerators, centers, strict=True)]
                    candidate = [value / mass for value in numerators]
                    error = distance(candidate, ref) / radius
                    key = f"{label}/{restore_mass}"
                    errors[key] = error
                    counts[key] += error <= 1 / 128
            deltas.append(dict(resolution=resolution, call=call, head=head, row=i, errors=errors))
    assert len(deltas) == 48
    return dict(passing=totals, rows=deltas)


def epsilon_control():
    mass = EPSILON / 4
    center = [2.0]
    corrected, = output([0.0], mass, center, False, EPSILON)
    expected = 2 * mass / (mass + EPSILON)
    assert corrected == expected
    return dict(mass=mass, corrected=corrected, unconditional_center=center[0], expected=expected)


def quality():
    families = ("smooth", "balanced", "outlier", "small_denominator")
    return dict(
        prior={kind: assess_family(kind, 0) for kind in families},
        held={kind: assess_family(kind, 4) for kind in families},
        archived_pv=archive_control(), epsilon=epsilon_control(),
    )
