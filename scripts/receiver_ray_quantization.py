"""Compare scalar-generated integer codes under source and receiver metrics."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import groupby, product
import json
from math import lcm
from pathlib import Path
from statistics import median

from audit_gemm_rms_periodic import exact_after_rms
from learned_column_observer import inner, nearest, rounded
from learned_column_observer_inputs import PROTOCOL as CAPTURE_PROTOCOL, ROOT, captured


PROTOCOL = ROOT / "data/receiver-ray-quantization-20261216/protocol.json"


def quantize(values, scale, limit):
    a, b = scale.numerator, scale.denominator
    return tuple(max(-limit, min(limit, nearest(x*b, a))) for x in values)


def decode_dyadic(scale, bits):
    exponent = scale.numerator.bit_length()-scale.denominator.bit_length()
    leading = Fraction(2)**exponent
    if leading > scale:
        leading /= 2
    quantum = leading/(1 << (bits-1))
    ratio = scale/quantum
    decoded = nearest(ratio.numerator, ratio.denominator)*quantum
    assert decoded > 0 and decoded.denominator.bit_count() == 1
    return decoded


def score_over(a, b, best):
    return a > 0 and b > 0 and (best is None or a*best[1] > best[0]*b)


def source_metric(x, code, weights):
    dot = sum(a*b*w for a, b, w in zip(x, code, weights, strict=True))
    norm = sum(a*a*w for a, w in zip(code, weights, strict=True))
    return dot, norm


def scored_gain(a, b, c, d, e, gain):
    m, n = gain.numerator, gain.denominator
    dot = a*m+b*n
    energy = c*m*m+2*d*m*n+e*n*n
    return (dot**2 if dot > 0 else 0), energy


def receiver_gain(a, b, c, d, e, lower, upper):
    candidates = [lower, upper]
    denominator = b*c-a*d
    if denominator > 0:
        candidate = Fraction(a*e-b*d, denominator)
        if lower < candidate < upper:
            candidates.append(candidate)
    best = None
    selected = lower
    for candidate in candidates:
        p, q = scored_gain(a, b, c, d, e, candidate)
        if score_over(p, q, best):
            best, selected = (p, q), candidate
    return best, selected


def event_groups(values, limit):
    events = sorted((Fraction(2*k+1, 2*abs(x)), i, k)
                    for i, x in enumerate(values) if x for k in range(limit))
    for threshold, hits in groupby(events, key=lambda event: event[0]):
        odd, even = [], []
        for _, lane, k in hits:
            (odd if k % 2 else even).append(lane)
        yield threshold, odd, even


def block_optimum(values, weights, limit):
    code = [0]*len(values)
    if not any(values):
        return tuple(code), Fraction(1)
    dot = norm = 0
    best = None
    selected, gain = tuple(code), Fraction(1)
    for _, odd, even in event_groups(values, limit):
        for hits in (odd, even):
            for i in hits:
                norm += (2*abs(code[i])+1)*weights[i]
                code[i] += 1 if values[i] > 0 else -1
                dot += abs(values[i])*weights[i]
            if hits and score_over(dot*dot, norm, best):
                best, selected, gain = (dot*dot, norm), tuple(code), Fraction(dot, norm)
    return selected, gain


def block_score(inputs, selected, width, matrix, bias, reference, epsilon, tolerances, bits=0):
    codes = [q for q, _ in selected]
    gains = [decode_dyadic(s, bits) if bits else s for _, s in selected]
    denominator = lcm(*(s.denominator for s in gains))
    factors = [s.numerator*(denominator//s.denominator) for s in gains]
    assert len(inputs) == sum(map(len, codes))
    encoded = [sum(c*inner(row[j*width:(j+1)*width], code)
                   for j, (c, code) in enumerate(zip(factors, codes, strict=True)))
               for row in matrix]
    return score_vectors(encoded, bias, Fraction(1, denominator), reference, epsilon, tolerances)


def sweep(values, limit, matrix, bias, epsilon):
    """Track integer states across all scalar nearest-even breakpoints."""
    columns = list(zip(*matrix, strict=True))
    diagonal = [inner(col, col) for col in columns]
    ref = [inner(row, values)+offset for row, offset in zip(matrix, bias, strict=True)]
    reference_projections = [inner(col, ref) for col in columns]
    bias_projections = [inner(col, bias) for col in columns]
    constant_dot = inner(ref, bias)+epsilon
    constant_energy = inner(bias, bias)+epsilon
    peak = max(map(abs, values))
    min_gain, max_gain = Fraction(peak, 16*limit), Fraction(2*peak)
    code = [0]*len(values)
    encoded = [0]*len(bias)
    signs = [1 if x >= 0 else -1 for x in values]
    sd = sn = wd = wn = a = c = d = 0
    best = {}
    states = ties = 0

    def visit():
        nonlocal states
        states += 1
        for name, dot, norm in (("source_ray", sd, sn), ("column_ray", wd, wn)):
            previous = best.get(name)
            if score_over(dot*dot, norm, previous and previous[0]):
                best[name] = (dot*dot, norm), tuple(code), Fraction(dot, norm)
        score, gain = receiver_gain(a, constant_dot, c, d, constant_energy, min_gain, max_gain)
        previous = best.get("receiver_ray")
        if score is not None and score_over(*score, previous and previous[0]):
            best["receiver_ray"] = score, tuple(code), gain

    visit()
    for _, odd, even in event_groups(values, limit):
        if odd and even:
            ties += 1
        for hits in (odd, even):
            if not hits:
                continue
            for i in hits:
                sign = signs[i]
                increment = 2*abs(code[i])+1
                code[i] += sign
                sd += abs(values[i])
                sn += increment
                wd += diagonal[i]*abs(values[i])
                wn += diagonal[i]*increment
                col = columns[i]
                c += 2*sign*inner(encoded, col)+diagonal[i]
                a += sign*reference_projections[i]
                d += sign*bias_projections[i]
                encoded = [v+sign*w for v, w in zip(encoded, col, strict=True)]
            visit()
    assert tuple(code) == tuple(sign*limit if v else 0 for sign, v in zip(signs, values, strict=True))
    assert c == inner(encoded, encoded) and a == inner(ref, encoded) and d == inner(bias, encoded)
    return best, ref, diagonal, states, ties


def onto_visible(matrix, bias, code, gain, reference, epsilon, tolerances):
    encoded = [inner(row, code) for row in matrix]
    return score_vectors(encoded, bias, gain, reference, epsilon, tolerances)


def score_vectors(encoded, bias, gain, reference, epsilon, tolerances):
    numerator, denominator = gain.numerator, gain.denominator
    exact = [denominator*x for x in reference]
    candidate = [numerator*x+denominator*b for x, b in zip(encoded, bias, strict=True)]
    eps = epsilon*denominator**2
    with localcontext() as context:
        context.prec = 55
        ea = Decimal(inner(exact, exact)+eps).sqrt()
        eb = Decimal(inner(candidate, candidate)+eps).sqrt()
        rms = sum((Decimal(x)/ea-Decimal(y)/eb)**2
                  for x, y in zip(exact, candidate, strict=True)).sqrt()
        passed = [k for k in tolerances if exact_after_rms(exact, candidate, eps, k)]
        assert passed == [k for k in tolerances if rms <= Decimal(1)/k]
    return float(rms), passed


def choose_menu(values, scales, limit, weights, matrix, bias, reference, epsilon):
    best = {}
    b = inner(reference, bias)+epsilon
    en = inner(bias, bias)+epsilon
    for gain in scales:
        code = quantize(values, gain, limit)
        exact = [inner(row, code) for row in matrix]
        a = inner(reference, exact)
        c, d = inner(exact, exact), inner(bias, exact)
        p, q = scored_gain(a, b, c, d, en, gain)
        previous = best.get("receiver")
        if score_over(p, q, previous and previous[0]):
            best["receiver"] = (p, q), code, gain
        for name, metric in (("column", weights), ("source", [1]*len(weights))):
            dot, norm = source_metric(values, code, metric)
            previous = best.get(name)
            if score_over(dot*dot, norm, previous and previous[0]):
                best[name] = (dot*dot, norm), code, Fraction(dot, norm)
    return best


def tiny_controls():
    cases = 0
    for values in product(range(-2, 3), repeat=3):
        if not any(values):
            continue
        matrix = [[3, -1, 2], [1, 0, 3]]
        bias, epsilon, limit = [1, 2], 2, 2
        best, ref, diag, _, _ = sweep(values, limit, matrix, bias, epsilon)
        for code in product(range(-limit, limit+1), repeat=len(values)):
            for mode, weights in (("source_ray", [1]*len(values)), ("column_ray", diag)):
                dot, norm = source_metric(values, code, weights)
                assert dot <= 0 or not score_over(dot*dot, norm, best[mode][0])
        points = [threshold for threshold, _, _ in event_groups(values, limit)]
        middle = [(x+y)/2 for x, y in zip(points, points[1:])]+[2*points[-1]]
        gains = [Fraction(max(map(abs, values)), 16*limit), Fraction(2*max(map(abs, values)))]
        candidates = set(quantize(values, 1/inverse, limit) for inverse in points+middle)
        candidates.add((0,)*len(values))
        b, en = inner(ref, bias)+epsilon, inner(bias, bias)+epsilon
        for code in candidates:
            vec = [inner(w, code) for w in matrix]
            a, c, d = inner(ref, vec), inner(vec, vec), inner(bias, vec)
            test, _ = receiver_gain(a, b, c, d, en, *gains)
            assert test is None or not score_over(*test, best["receiver_ray"][0])
        cases += 1
    return cases


def replay(protocol, spec, captures):
    matrix, rows, bias, epsilon, info = captures
    bits = protocol["bits"]
    limit = (1 << (bits-1))-1
    tolerances = protocol["tolerance_denominators"]
    counts, records, samples = Counter(), [], {}
    for row_id, x in zip(info["selected"], rows, strict=True):
        peaks = max(map(abs, x))
        pot = 1 << ((peaks+limit-1)//limit-1).bit_length()
        peak = Fraction(peaks, limit)
        power_menu = [Fraction(pot)*(Fraction(2)**k) for k in protocol["power_of_two_offsets"]]
        simple_menu = [peak*k/protocol["peak_scale_denominator"] for k in protocol["peak_scale_numerators"]]
        best, reference, diagonal, states, ties = sweep(x, limit, matrix, bias, epsilon)
        simple = choose_menu(x, simple_menu, limit, diagonal, matrix, bias, reference, epsilon)
        power = choose_menu(x, power_menu, limit, diagonal, matrix, bias, reference, epsilon)
        previous = rounded(x, bits, spec["physical_k"])
        physical = [a+b for a, b in zip(x, (v for part in previous for v in part), strict=True)]
        outputs = {
            "physical_pot": onto_visible(matrix, bias, physical, Fraction(1), reference, epsilon, tolerances),
            "shared_pot": onto_visible(matrix, bias, quantize(x, Fraction(pot), limit),
                                       Fraction(pot), reference, epsilon, tolerances),
            "shared_peak": onto_visible(matrix, bias, quantize(x, peak, limit), peak, reference, epsilon, tolerances),
        }
        width = spec["physical_k"]
        for label, weights in (("physical_source", [1]*len(x)), ("physical_column", diagonal)):
            selected = [block_optimum(x[j:j+width], weights[j:j+width], limit)
                        for j in range(0, len(x), width)]
            outputs[label] = block_score(x, selected, width, matrix, bias, reference, epsilon, tolerances)
            for precision in protocol["decode_significand_bits"]:
                outputs[f"{label}/d{precision}"] = block_score(
                    x, selected, width, matrix, bias, reference, epsilon, tolerances, precision)
        best.update(column_menu=simple["column"], source_menu=simple["source"], receiver_pot_menu=power["receiver"])
        for name, (claimed, code, gain) in best.items():
            if name in ("source_ray", "source_menu", "column_ray", "column_menu"):
                weights = [1]*len(x) if name.startswith("source") else diagonal
                dot, norm = source_metric(x, code, weights)
                assert claimed == (dot*dot, norm)
            else:
                v = [inner(w, code) for w in matrix]
                score = scored_gain(inner(reference, v), inner(reference, bias)+epsilon, inner(v, v),
                                    inner(bias, v), inner(bias, bias)+epsilon, gain)
                assert score == claimed
            outputs[name] = onto_visible(matrix, bias, code, gain, reference, epsilon, tolerances)
            if name in ("source_menu", "column_menu", "receiver_ray"):
                for precision in protocol["decode_significand_bits"]:
                    rounded_gain = decode_dyadic(gain, precision)
                    outputs[f"{name}/d{precision}"] = onto_visible(
                        matrix, bias, code, rounded_gain, reference, epsilon, tolerances)
        assert not score_over(*best["column_menu"][0], best["column_ray"][0])
        assert not score_over(*best["source_menu"][0], best["source_ray"][0])
        assert not score_over(*best["receiver_pot_menu"][0], best["receiver_ray"][0])
        for name, (error, passes) in outputs.items():
            samples.setdefault(name, []).append(error)
            for k in passes:
                counts[f"{name}/{k}"] += 1
        records.append(dict(row=row_id, states=states, mixed_ties=ties,
                            errors={name: row[0] for name, row in outputs.items()}))
    return dict(counts=counts, cases=records, medians={k: median(v) for k, v in samples.items()},
                worst={k: max(v) for k, v in samples.items()}, controls=tiny_controls())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    protocol = json.loads(PROTOCOL.read_bytes())
    spec = json.loads(CAPTURE_PROTOCOL.read_bytes())
    result = replay(protocol, spec, captured(spec))
    target.mkdir(parents=True, exist_ok=True)
    (target/"summary.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(json.dumps({k: result[k] for k in ("counts", "medians", "worst", "controls")}, sort_keys=True))


if __name__ == "__main__":
    main()
