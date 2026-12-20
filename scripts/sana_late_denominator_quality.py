"""Price knowledge at the attention quotient using controlled finite operands."""

from collections import Counter
import json
from math import fsum, ldexp

from attention_value_certificate import PROTOCOL, heads
from centered_attention_values import centered_scores, code_scores, distance, output, outward
from sana_linear_head_quality import CHANNELS, EPSILON, bf16, f32, fdot, fp8, score_fixture


U = 2**-24
FAMILIES = ("smooth", "balanced", "outlier", "small_denominator")


def maximum(a):
    return max(abs(value) for col in a for value in col)


class Observer:
    """Summaries computed per score head before issuing any queries."""

    def __init__(self, a, b, qscore, qb, center, eps, steps):
        self.b = b
        self.qb = qb
        self.eps = eps
        self.gamma = (steps + 2) * U / (1 - (steps + 2) * U)
        self.center = max(map(abs, center))
        original = [[x - c * mass for x, mass in zip(col, b, strict=True)]
                    for col, c in zip(a, center, strict=True)]
        self.reference_residual = maximum(original)
        self.coded_residual = maximum(qscore)
        self.residual_delta = max(abs(x - y) for col, qcol in zip(original, qscore, strict=True)
                                  for x, y in zip(col, qcol, strict=True))
        self.peak_b = max(b)
        self.delta_b = max(abs(x - y) for x, y in zip(b, qb, strict=True))
        self.peak_a = maximum(a)
        assert all(mass > 0 or all(col[i] == 0 for col in a)
                   for i, mass in enumerate(b))
        self.output_peak = max(abs(col[i]) / mass for i, mass in enumerate(b) if mass > 0 for col in a)

    def verify(self, q, qq, narrow_mass, narrow_numerator):
        raw_lower, raw_upper = outward(fsum(q))
        narrow_lower, narrow_upper = outward(fsum(qq))
        _, delta_q = outward(fsum(abs(x - y) for x, y in zip(q, qq, strict=True)))
        g = self.gamma
        d_observed = f32(narrow_mass + self.eps)
        delta_d = self.peak_b * delta_q + self.delta_b * narrow_upper
        delta_n = self.reference_residual * delta_q + self.residual_delta * narrow_upper
        raw_min = self.eps + min(self.b) * raw_lower
        raw_max = self.eps + self.peak_b * raw_upper
        coded_min = self.eps + min(self.qb) * narrow_lower

        # The early rule only has positive masses. Price the operand error
        # first and check the same finite-roundoff allowance on all policies.
        fp32_n = g * narrow_upper * self.coded_residual
        round_d = g / (1 - g) * d_observed
        delta_observed_d = delta_d + round_d
        late_min = max(raw_min, d_observed - delta_observed_d)
        approx_peak = (1 + g) * narrow_upper * self.coded_residual
        observed_peak = max(map(abs, narrow_numerator))
        ref_actual = (
            (g * raw_upper * self.peak_a + self.output_peak * g * raw_max)
            / ((1 - g) * late_min)
            + 2 * U * self.output_peak
        )
        ref_early = (
            (g * raw_upper * self.peak_a + self.output_peak * g * raw_max)
            / ((1 - g) * raw_min)
            + 2 * U * self.output_peak
        )
        # Two divides, multiplication and restoration in the declared
        # finite epilogue. Include the rounding in d = FP32(mass + eps).
        epilogue_late = 8 * U * (approx_peak / d_observed + self.center)
        epilogue_early = 8 * U * (approx_peak / ((1 - g) * coded_min) + self.center)
        epilogue_ideal = 8 * U * (observed_peak / d_observed + self.center)
        early = (
            (delta_n + (raw_upper * self.reference_residual + self.eps * self.center) * delta_d / raw_min)
            / coded_min + ref_early
            + (fp32_n + ((narrow_upper * self.coded_residual + self.eps * self.center) / coded_min)
               * g * (self.eps + max(self.qb) * narrow_upper)) / ((1 - g) * coded_min)
            + epilogue_early
        )

        def late_bound(peak, epilogue):
            normalized_peak = (peak + self.center * self.eps) / d_observed
            return ((delta_n + fp32_n + normalized_peak * delta_observed_d) / late_min
                    + ref_actual + epilogue)

        return dict(early=early, denominator=late_bound(approx_peak, epilogue_late),
                    denominator_peak=late_bound(observed_peak, epilogue_ideal))


def test_family(kind, first_seed):
    per_head = []
    summary = Counter()
    for seed in range(first_seed, first_seed + 4):
        _, _, radius, queries, keys, values = score_fixture(kind, seed, return_operands=True)
        a = [[fdot(key, col) for key in keys] for col in values]
        b = [fdot(key, [1.0] * len(key)) for key in keys]
        pivot = max(range(CHANNELS), key=b.__getitem__)
        centers = [bf16(col[pivot] / b[pivot]) if b[pivot] else 0.0 for col in a]
        r = [[f32(value - f32(c * bi)) for value, bi in zip(col, b, strict=True)]
             for col, c in zip(a, centers, strict=True)]
        qr, qb = code_scores(r, b, "fp8_separate_scales")
        wr, wb = code_scores(r, b, "bf16")
        observer = Observer(a, b, qr, qb, centers, EPSILON, CHANNELS)
        qs = []
        for q in queries:
            qq = fp8(q)
            ref = output([fdot(q, col) for col in a], fdot(q, b), [0] * CHANNELS, True, EPSILON)
            mass = fdot(qq, qb)
            n = [fdot(qq, col) for col in qr]
            narrow = output(n, mass, centers, True, EPSILON)
            qw = list(map(bf16, q))
            wide = output([fdot(qw, col) for col in wr], fdot(qw, wb), centers, True, EPSILON)
            error = distance(narrow, ref)
            limit = radius / 128
            bounds = observer.verify(q, qq, mass, n)
            assert all(error <= bound + radius * 2e-15 for bound in bounds.values()), (kind, error, bounds)
            flags = {name: bound <= limit for name, bound in bounds.items()}
            flags.update(oracle=error <= limit, fallback_safe=distance(wide, ref) <= limit)
            for name, ok in flags.items():
                summary[name] += ok
            qs.append(flags)
        per_head.append(qs)
    return dict(counts=summary, heads=per_head)


def archived_softmax():
    """Control where the represented normalization mass is known from P alone."""
    counts = Counter()
    for _, probabilities, v, ep, ev in heads(json.loads(PROTOCOL.read_bytes())):
        values = [[ldexp(x, ev) for x in col] for col in zip(*v, strict=True)]
        center = [bf16(fsum(col) / len(col)) for col in values]
        r = [[x - c for x in col] for col, c in zip(values, center, strict=True)]
        compact = [fp8(col) for col in r]
        ones = [1.0] * len(v)
        observer = Observer(values, ones, compact, ones, center, 0.0, len(v))
        radius = maximum(values)
        for p in probabilities:
            q = [ldexp(x, ep) for x in p]
            qq = fp8(q)
            # P or its code stream gives the same mass as a dot against ones.
            observed = fdot(qq, ones)
            from_source = 0.0
            for value in qq:
                from_source = f32(from_source + value)
            assert from_source == observed and observed > 0
            n = [fdot(qq, col) for col in compact]
            ref = output([fdot(q, col) for col in values], fdot(q, ones), [0] * len(values), True, 0.0)
            opt = output(n, observed, center, True, 0.0)
            error = distance(ref, opt)
            bounds = observer.verify(q, qq, observed, n)
            assert all(error <= bound + radius * 2e-15 for bound in bounds.values())
            counts["queries"] += 1
            counts["oracle"] += error <= radius / 128
            for label, bound in bounds.items():
                counts[label] += bound <= radius / 128
    assert counts["queries"] == 48
    return counts


def quality():
    return dict(
        prior={kind: test_family(kind, 0) for kind in FAMILIES},
        held={kind: test_family(kind, 4) for kind in FAMILIES},
        archived_pv=archived_softmax(),
    )
