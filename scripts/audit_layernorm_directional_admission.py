"""Verify signed directional FP8 admission across a late LayerNorm correction."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from itertools import product
import json
from math import isqrt
from pathlib import Path

from archived_grn_directional_credit import encode_vectors
from audit_layernorm_early_projection import (
    DIVISORS, EARLY_ANCHORS, EPS, captured, certified_root, dot, frozen_control,
    normalize, quantize, rn32, round_port, squared_distance, stream_moments,
)
from partial_gram_contrast import integer_units
from whole_receiver_bounds import gram, limits, multiply, power_two
from whole_receiver_proposals import jacobi


RANKS = (0, 1, 2, 4, 8, 16, 32, 64, 96)
FRAME_BITS = 14
PROBE_BITS = 16
U = power_two(-24)
TINY = power_two(-149)


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def root_up(value):
    """Outward dyadic norm bound without trusting a float square root."""
    if not value:
        return F(0)
    assert value > 0
    ratio = F(value)
    exp = ((ratio.numerator.bit_length()-ratio.denominator.bit_length()) // 2) - 24
    unit = power_two(exp)
    scaled = ratio / unit**2
    lower = isqrt(scaled.numerator//scaled.denominator)
    return unit*(lower + (lower*lower != scaled))


def root_sum_allows(left, right, budget):
    balance = budget-left-right
    return balance >= 0 and balance*balance >= 4*left*right


class Frame:
    def __init__(self, projection):
        weights = projection.weights
        physical = gram(transpose(weights))
        proposed, _ = jacobi(physical)
        basis = [[round(value * (1 << FRAME_BITS)) for value in row] for row in proposed]
        self.lower, self.upper = limits(gram(basis))
        assert self.lower > 0
        columns = transpose(basis)
        transformed = multiply(columns, multiply(physical, basis))
        major = [max(1, g[i] + sum(abs(x) for j, x in enumerate(g) if j != i))
                 for i, g in enumerate(transformed)]
        order = sorted(range(len(major)), key=lambda i: (-major[i], i))
        self.basis = [columns[i] for i in order]
        self.major = [major[i]*projection.unit**2 for i in order]
        self.vectors = multiply(self.basis[:RANKS[-1]], weights)
        self.encoded = encode_vectors(self.vectors, PROBE_BITS)
        self.unit = projection.unit
        self.side = [dot(column, projection.moment) for column in self.basis]
        self.side_sq = dot(self.side, self.side)
        self.side_probe = [dot(row, self.side) for row in transpose(self.basis)]
        self.tile_upper = []
        if len(weights[0]) == 384:
            for start,end in ((0,256),(256,384)):
                tile = [row[start:end] for row in weights]
                tile_gram = gram(transpose(tile))
                rotated = multiply(self.basis,multiply(tile_gram,transpose(self.basis)))
                self.tile_upper.append(limits(rotated)[1]*self.unit**2)

    def observer(self, residual):
        raw_energy = dot(residual, residual)
        units, exp = integer_units(residual)
        lattice = self.unit*power_two(exp)
        exact = [dot(row, units)*lattice for row in self.vectors]
        narrow = [dot(codes, units)*step*lattice for step, codes, _ in self.encoded]
        radius_sq = [radius*raw_energy*self.unit**2 for _, _, radius in self.encoded]
        assert all((a-b)**2 <= r for a, b, r in zip(exact, narrow, radius_sq, strict=True))
        return exact, narrow, radius_sq, raw_energy

    def output_view(self, represented):
        return (dot(represented, represented),
                [dot(column, represented) for column in self.basis[:RANKS[-1]]],
                dot(represented, self.side_probe))


def prefix_states(observed, radius_sq, raw_energy, major):
    measured = F(0)
    head_uncertainty = F(0)
    for rank in range(len(observed)+1):
        if rank:
            value, error = observed[rank-1], radius_sq[rank-1]
            head_uncertainty += error
            minimum = max(0, abs(value)-root_up(error))
            measured += minimum**2/major[rank-1]
        if rank in RANKS:
            assert measured <= raw_energy
            tail = major[rank]*(raw_energy-measured) if rank < len(major) else 0
            yield rank, tail, head_uncertainty


def signed_test(frame, output, observed, tail, noise, factor, blind):
    """Upper bound on factor*||error||² minus worst-case reference energy."""
    norm, queries, cross = output
    rank = len(observed)
    head_sq = dot(observed, observed)
    head_cross = dot(observed, queries[:rank])
    remainder = dot(queries[:rank], queries[:rank])
    full_bound = frame.upper*norm
    lower = frame.lower*norm
    bottom = full_bound-remainder
    if blind and frame.side_sq:
        side_cross = dot(observed, frame.side[:rank])
        center = (cross-side_cross)/frame.side_sq
        # ||P_c^perp(h-e_H)||² lower bound and its unseen-coordinate
        # energy upper bound, without a complete output-frame product.
        center_sq = (cross-side_cross)**2/frame.side_sq
        lower = lower+head_sq-2*head_cross-center_sq
        bottom += -2*center*(cross-dot(queries[:rank], frame.side[:rank]))
        bottom += center**2*(frame.side_sq-dot(frame.side[:rank], frame.side[:rank]))
        reduced = dot(frame.side[:rank], frame.side[:rank])/frame.side_sq
        curve = factor-reduced
    else:
        lower = lower+head_sq-2*head_cross
        curve = factor-1
    assert bottom >= 0 and curve >= 0
    eta = root_up(noise)
    # Unrestricted port and coefficient uncertainty is paid separately
    # from the orthogonal bound on the unobserved coordinates.
    extra = factor*(2*root_up(head_sq+tail)*eta+noise) + 2*root_up(full_bound)*eta
    margin = lower-factor*head_sq-curve*tail-extra
    return margin >= 0 and margin**2 >= 4*tail*bottom


def scalar_test(frame, output, observed, tail, head_noise, port_noise, factor, blind):
    norm, _, cross = output
    lower = frame.lower * norm
    if blind and frame.side_sq:
        lower -= cross**2/frame.side_sq
    lower = max(0, lower)
    # In the transformed frame, the numerator error is bounded by the
    # known center plus uncertainty from probe coefficients and the port.
    radius = root_up(head_noise)+root_up(port_noise)
    limit = lower/(root_up(factor)+1)**2
    return root_sum_allows(dot(observed, observed)+tail, radius**2, limit)


def round_error(value):
    return (U*abs(value)+TINY)/(1-U)


def moment_interval(residual, mean, variance):
    """Bound FP32 anchored moment error including the rounded subtraction."""
    n = len(residual)
    load_peak = max(abs(rn32(x)) for x in residual)
    displacement = round_error(load_peak)
    denominator = 1-n*U
    additive = n*TINY/denominator
    mean_accum = n*U*load_peak/denominator + additive/n
    second_accum = n*U*load_peak**2/denominator + additive/n
    # The second mean entered one final fused variance subtraction.
    # Its represented magnitude is bounded using the accumulated squares.
    second_magnitude = (load_peak**2 + second_accum)*(1+U)+TINY
    mean_error = displacement+mean_accum+round_error(mean)
    second_error = displacement*(2*load_peak+displacement)+second_accum+round_error(second_magnitude)
    variance_error = second_error+mean_error*(2*abs(mean)+mean_error)+round_error(variance)
    return mean_error, max(F(0),variance-variance_error), max(F(0),variance+variance_error)


def finite_case(residual, early, projection, exact_mean, exact_inv):
    mean, variance = stream_moments(residual)
    if variance < 0:
        return None
    displacement, lower, upper = moment_interval(residual, mean, variance)
    exact_second = dot(residual, residual)/len(residual)
    shifted_variance = exact_second-exact_mean**2
    assert abs(exact_mean-mean) <= displacement and lower <= shifted_variance <= upper
    minimum = rn32(1/certified_root(upper+EPS))
    maximum = rn32(1/certified_root(lower+EPS))
    assert minimum <= exact_inv <= maximum
    represented = rn32(1/certified_root(variance+EPS))
    gain_error = max(abs(represented/x-1) for x in (minimum, maximum))
    ideal_adjusted = [a-mean*c for a, c in zip(early, projection.moment, strict=True)]
    finite = [rn32(represented*rn32(a-rn32(mean*c)))
              for a, c in zip(early, projection.rounded_moment, strict=True)]
    scaled = [x/represented for x in finite]
    correction_sq = squared_distance(scaled, ideal_adjusted)
    return scaled, finite, gain_error, displacement, correction_sq


def operand_choices(source, anchors):
    results = []
    for name, anchor in zip(EARLY_ANCHORS, anchors, strict=True):
        shifted = [x-anchor for x in source]
        operand = quantize(shifted, "fp8")
        res = [q-x for q, x in zip(operand, shifted, strict=True)]
        results.append((dot(res, res), name, anchor, shifted, operand, res))
    return results


def remove_components(values, basis):
    result = list(values)
    for previous, energy in basis:
        ratio = F(dot(result, previous), energy)
        result = [value-ratio*direction for value, direction in zip(result, previous, strict=True)]
    return result


def orthogonal_basis(rows):
    basis = []
    for row in rows:
        residual = remove_components(row, basis)
        energy = dot(residual, residual)
        if energy:
            basis.append((residual, energy))
    return basis


def cell_witness(projection, frame, operand, old, shifted, anchor, selector, h, error, rank):
    """Search exact same-query reflections. The input cells are continuous."""
    exposures = [max(map(abs, shifted[i:i+256])) for i in range(0,len(shifted),256)]
    # Protect the prefix that selects the anchor and preserve every
    # original packet maximum. Directions use only selected interior lanes.
    eligible = [i for i in range(16,len(operand)) if abs(shifted[i]) < exposures[i//256]]
    gradient = [(31*32+31)*v + w for v, w in zip(error,h,strict=True)]
    grad = multiply([gradient], projection.weights)[0]
    chosen = sorted(eligible,key=lambda j: abs(grad[j]),reverse=True)[:48]
    data = [old[i] for i in chosen]
    if not chosen:
        return "fixed"
    constraints = [[1]*len(chosen), [operand[i] for i in chosen]]
    constraints += [[row[i] for i in chosen] for row in frame.vectors[:rank]]
    constraints += [[codes[i] for i in chosen] for _, codes, _ in frame.encoded[:rank]]
    basis = orthogonal_basis(constraints)
    radial = remove_components(data,basis)
    power = dot(radial,radial)
    if not power:
        return "fixed"
    derivative = remove_components([grad[i] for i in chosen],basis+[(radial,power)])
    if not any(derivative):
        return "fixed"
    tangent_scale = max(map(abs,radial))/max(map(abs,derivative))
    tangent = [x*tangent_scale for x in derivative]
    t_square = dot(tangent,tangent)
    assert dot(tangent,radial) == 0
    rad_output, tan_output = [[dot([w[i] for i in chosen], row)*projection.unit
                               for w in projection.weights] for row in (radial,tangent)]
    outcome = "no-danger-found"
    for exp in range(-12,3):
        slope = power_two(exp)
        change = 2*slope*power/(t_square+slope*slope*power)
        replacement = [value+change*(t-slope*r) for value,t,r in zip(error,tan_output,rad_output,strict=True)]
        if dot(replacement,replacement)*32**2 <= squared_distance(h,replacement):
            continue
        outcome = "same-summary"
        candidate = list(old)
        for i,t,r in zip(chosen,tangent,radial,strict=True):
            candidate[i] += change*(t-slope*r)
        assert dot(candidate,candidate) == dot(old,old)
        assert sum(candidate) == sum(old) and dot(candidate,operand) == dot(old,operand)
        assert all(dot(row,candidate)==dot(row,old) for row in frame.vectors[:rank])
        assert all(dot(codes,candidate)==dot(codes,old) for _,codes,_ in frame.encoded[:rank])
        new_shifted = [q-e for q,e in zip(operand,candidate,strict=True)]
        if any(abs(new_shifted[i]) > exposures[i//256] for i in chosen):
            continue
        if quantize(new_shifted,"fp8") != operand:
            continue
        source = [x+anchor for x in new_shifted]
        assert source[:16] == [x+anchor for x in shifted[:16]]
        first = source[:16]
        anchors = (F(0), source[0], rn32((min(first)+max(first))/2))
        preferred = min(operand_choices(source,anchors),key=lambda entry:entry[0])
        if preferred[1] != selector:
            continue
        # The observed residual norm and correction scalars are identical.
        # The returned matrix value is unchanged because its codes are.
        return "same-cells-and-mean-scale"
    return outcome


def mixed_width(source, anchors, projection, frame, mean, inv, target, energy):
    """Keep the full FP8 tile and widen its K128 tail at matched LHS issue count."""
    if len(source) != 384:
        return None
    alternatives = []
    for label, anchor in zip(EARLY_ANCHORS,anchors,strict=True):
        x = [v-anchor for v in source]
        q = quantize(x[:256],"fp8")+quantize(x[256:],"bf16")
        res = [a-b for a,b in zip(q,x,strict=True)]
        alternatives.append((dot(res,res),label,anchor,x,q,res))
    _, name, anchor, x, q, res = min(alternatives,key=lambda a:a[0])
    early, rounding_sq = round_port(projection.exact(q))
    corrected = [a-(mean-anchor)*c for a,c in zip(early,projection.moment,strict=True)]
    error = squared_distance(corrected,target)
    major = sum(root_up(lam*dot(v,v)) for lam,v in zip(frame.tile_upper,(res[:256],res[256:]),strict=True))**2
    radius = frame.upper*rounding_sq
    outcomes = {}
    for d in DIVISORS:
        fact = F(d*d*frame.upper,frame.lower)
        blind = signed_test(frame,frame.output_view(early),[],major,radius,fact,True)
        ready = signed_test(frame,frame.output_view(corrected),[],major,radius,fact,False)
        assert not (blind or ready) or d*d*error <= energy
        outcomes[str(d)] = dict(observed=d*d*error<=energy,blind=blind,mean=ready)
    finite = finite_case(x,early,projection,mean-anchor,inv)
    if finite:
        _, y, _, _, _ = finite
        realized = squared_distance(y,[inv*a for a in target])/(energy*inv**2)
    else:
        realized = None
    return dict(anchor=name, exact_error=float(error/energy),
                finite_error=None if realized is None else float(realized),
                tests=outcomes, lhs_bytes=512, issues=2)


def classify(source, projection, frame, witness=False):
    mean, _, inv = normalize(source)
    target = [a-mean*c for a, c in zip(projection.exact(source), projection.moment, strict=True)]
    energy = dot(target,target)
    head = source[:16]
    anchors = (F(0), source[0], rn32((min(head)+max(head))/2))
    _, name, anchor, shifted, operand, residual = min(operand_choices(source, anchors), key=lambda x:x[0])
    early, rounding_sq = round_port(projection.exact(operand))
    exact, packed, uncertainty, source_energy = frame.observer(residual)
    corrected = [a - (mean-anchor)*c for a, c in zip(early, projection.moment, strict=True)]
    early_view = frame.output_view(early)
    mean_view = frame.output_view(corrected)
    actual_error = squared_distance(corrected,target)
    alternatives = {}
    if witness and actual_error*32**2 <= energy:
        error = [x-y for x,y in zip(corrected,target,strict=True)]
        alternatives = {str(r): cell_witness(projection,frame,operand,residual,shifted,anchor,name,corrected,error,r)
                        for r in (0,4,8)}
    raw_port = frame.upper*rounding_sq
    finite = finite_case(shifted, early, projection, mean-anchor, inv)
    if finite:
        scaled, actual, gain_error, mean_radius, correction_sq = finite
        finite_error = squared_distance(actual,[inv*x for x in target])
        finite_view = frame.output_view(scaled)
        late_radius = root_up(frame.upper*correction_sq)+mean_radius*root_up(frame.side_sq)
    else:
        finite_error = None
    results = {}
    for mode, observations, variances in (("exact", exact, [0]*len(exact)), ("int16", packed, uncertainty)):
        for rank, tail, head_noise in prefix_states(observations, variances, source_energy, frame.major):
            part = observations[:rank]
            radius = root_up(head_noise)+root_up(raw_port)
            for d in DIVISORS:
                factor = F(d*d*frame.upper, frame.lower)
                ok = actual_error*d*d <= energy
                tests = {}
                for label, h, blind in (("blind", early_view, True), ("mean", mean_view, False)):
                    naive = scalar_test(frame,h,part,tail,head_noise,raw_port,factor,blind)
                    signed = signed_test(frame,h,part,tail,radius**2,factor,blind)
                    assert not (naive or signed) or ok
                    tests[f"{label}-scalar"] = naive
                    tests[f"{label}-signed"] = naive or signed
                if finite and gain_error < F(1,d):
                    remaining = (F(1,d)-gain_error)/(1+gain_error)
                    paid = F(frame.upper, frame.lower)/remaining**2
                    good = signed_test(frame,finite_view,part,tail,(radius+late_radius)**2,paid,False)
                    assert not good or finite_error*d*d <= energy*inv**2
                else:
                    good = False
                tests["finite"] = good
                results[f"{mode}/{rank}/{d}"] = tests
    return dict(anchor=name, exact_error=float(actual_error/energy),
                finite_error=float(finite_error/(energy*inv**2)) if finite is not None else None, tests=results,
                witnesses=alternatives, mixed_width=mixed_width(source,anchors,projection,frame,mean,inv,target,energy))


def controls():
    checks = Counter()
    # Identity frame. Enumerate all tested tail vectors in the certified
    # ball, means, and known first-coordinate errors in a small lattice.
    class Identity:
        lower = upper = 1
        side = (F(1), F(0))
        side_sq = F(1)
    frame = Identity()
    for a, b, known, radius, unknown_mean in product(range(-4, 5), range(-4, 5),
                                                      range(-2, 3), (0, 1, 2), (False, True)):
        output = (F(a*a+b*b), [F(a)], F(a))
        admitted = signed_test(frame,output,[F(known)],F(radius**2),0,F(4),unknown_mean)
        if admitted:
            for e in range(-radius,radius+1):
                truth = (b-e)**2 if unknown_mean else (a-known)**2+(b-e)**2
                assert 4*(known*known+e*e) <= truth
        checks["ratio"] += 1
        checks["allowed"] += admitted
    assert checks["allowed"] > 0
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    prepared = {}
    rows = []
    for cohort, block, position, source, projection, _, hashes in (*captured(), *frozen_control()):
        if block not in prepared:
            prepared[block] = Frame(projection)
        result = classify(source, projection, prepared[block], witness=cohort=="captured")
        rows.append(dict(cohort=cohort, block=block, position=position, k=len(source),
                         n=len(projection.weights), hashes=hashes, **result))
    assert len(rows) == 74
    args.output.parent.mkdir(exist_ok=True, parents=True)
    payload = dict(controls=checks, frame_bits=FRAME_BITS, probe_bits=PROBE_BITS, rows=rows)
    args.output.write_bytes(gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0))
    print(f"Verified {dict(checks)} and {len(rows)} directional LayerNorm rows.")


if __name__ == "__main__":
    main()
