"""Keep the full residual Gram fixed while moving inside quantizer cells."""

from itertools import combinations_with_replacement
from math import sqrt

import numpy as np

from audit_wan_normalized_contrast import EPSILON, code_source, product_vector
from contrast_operand_lowering import INPUT, transform
from dyadic_activation_codebook import E2M1, E4M3FN
from quantizer_cell_support import signed_cell


TWICE_INVERSE = ((2, 1, 1, 0), (0, 1, -1, 0), (0, 1, 1, 0), (0, 1, -1, -2))
NORMALS = ((1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))


def term_rows(raw, route):
    return transform(INPUT, raw) if route == 'temporal-winograd' else raw


def prepare_cells(terms, fmt, spans):
    encoded = tuple(code_source(row, fmt) for row in terms)
    exponent = max(common for _, common in encoded)
    lattice = 1 << exponent
    ranges, codes, residuals = [], [], []
    for row, (decoded, common) in zip(terms, encoded, strict=True):
        if fmt.startswith('int'):
            lo, hi = signed_cell(row, decoded, int(fmt[3:]), spans, (1,)*len(row), False)
        else:
            book = {'e4m3': E4M3FN, 'e2m1': E2M1}[fmt]
            lo, hi = book.signed_cells(tuple(v << common for v in row), decoded,
                                       spans, (1,)*len(row), common)
        shift = exponent - common
        ranges.append(tuple((-int(b) << shift, -int(a) << shift) for a,b in zip(lo,hi,strict=True)))
        q = tuple(v << shift for v in decoded)
        codes.append(q)
        residuals.append(tuple(x*lattice-d for x,d in zip(row,q,strict=True)))
    return exponent, tuple(codes), tuple(residuals), tuple(ranges), encoded


def packet_extrema(rows, spans):
    limits, anchors = [], set()
    for row in rows:
        view = {}
        for start, stop in spans:
            values = row[start:stop]
            lo, hi = min(values), max(values)
            view[start] = lo, hi
            anchors.update((start + values.index(lo), start + values.index(hi)))
        limits.append(view)
    return limits, anchors


def native_value(value, exponent):
    if not value:
        return True
    magnitude = abs(value)
    trailing = (magnitude & -magnitude).bit_length() - 1
    width = magnitude.bit_length()
    return width-trailing <= 8 and exponent+trailing >= -133 and exponent+width-1 <= 127


def projection(residuals, lanes, normal):
    signed = [sum(row[i]*v for i,v in zip(lanes,normal,strict=True)) for row in residuals]
    if any(v % 2 for v in signed):
        return None
    step = tuple(v//2 for v in signed)
    return step if any(step) else None


def inverse_step(step, route, lattice):
    if route == 'temporal-winograd':
        twice = tuple(sum(a*b for a,b in zip(row,step,strict=True)) for row in TWICE_INVERSE)
        divisor = 2*lattice
    else:
        twice, divisor = step, lattice
    return tuple(v//divisor for v in twice) if all(v % divisor == 0 for v in twice) else None


def invariant(rows, labels):
    """Integer sums and every residual inner product per position group."""
    return tuple(tuple(sum(row[i] for i in lanes) for row in rows) +
                 tuple(sum(a[i]*b[i] for i in lanes) for a,b in combinations_with_replacement(rows,2))
                 for lanes in labels)


def normalized_pair(x):
    a,b = [v/(sqrt(float(np.mean(v*v))+EPSILON)) for v in x]
    return b-a


def skew_energy(directions, residuals):
    """Squared norm of the relative-loss derivative along shared rotations."""
    a = directions - directions.mean(axis=1, keepdims=True)
    e = residuals - residuals.mean(axis=1, keepdims=True)
    ae = a @ e.T
    first = float(np.sum((a @ a.T)*(e @ e.T)))
    second = float(np.trace(ae @ ae))
    assert first-second >= -1e-10*max(first,1.)
    return max(0., (first-second)/2)


def gradient_rotation(values, candidate, weights, residuals, groups, divisor):
    reference = normalized_pair(values)
    target = 2*((divisor**2-1)*reference-divisor**2*candidate)
    directional = []
    for sign, value, branch in zip((-1,1), values, weights, strict=True):
        mass = float(np.mean(value*value)) + EPSILON
        result = sign*(target-value*(target @ value)/(mass*len(value)))/sqrt(mass)
        directional.append(tuple(result @ block for block in branch))
    combined = np.asarray(directional[0]) + np.asarray(directional[1])
    return sqrt(sum(skew_energy(combined[:,g],residuals[:,g]) for g in groups if len(g)>=2))


def search(raw, fmt, route, unit, source_shift, weights, labels, seed, rounds, packet_width=256):
    terms = term_rows(raw,route)
    width = len(terms[0])
    spans = tuple((i, min(i+packet_width,width)) for i in range(0,width,packet_width))
    exponent, encoded, residuals, lower_upper, original_codes = prepare_cells(terms,fmt,spans)
    lattice = 1 << exponent
    source_limits, raw_anchors = packet_extrema(raw,spans)
    term_limits, term_anchors = packet_extrema(terms,spans)
    groups = tuple(tuple(map(int,np.flatnonzero(labels==key))) for key in range(int(labels.max())+1))
    assert all(group and min(group)//packet_width==max(group)//packet_width for group in groups)
    blocked = raw_anchors | term_anchors
    movable = [[i for i in group if i not in blocked] for group in groups]
    current, errors = [list(row) for row in raw], [list(row) for row in residuals]
    fitted_terms = [list(row) for row in terms]
    target = np.asarray(encoded,dtype=float)/(unit*lattice)
    fixed_outputs = tuple(product_vector(branch,target) for branch in weights)
    y = normalized_pair(fixed_outputs)
    current_outputs = tuple(product_vector(branch,np.asarray(terms,dtype=float)/unit) for branch in weights)

    def objective(values):
        reference = normalized_pair(values)
        denominator = float(np.linalg.norm(reference))
        numerator = float(np.linalg.norm(y-reference))
        return numerator, denominator, numerator/max(denominator,1e-300)

    start = score = objective(current_outputs)
    uniform_residuals = np.asarray(residuals,dtype=float)/(unit*lattice)
    local_slope = gradient_rotation(current_outputs,y,weights,uniform_residuals,movable,8)
    proposals = inside = accepted = 0
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        for group in movable:
            order = tuple(map(int,rng.permutation(group)))
            for k in range(0,len(order)-3,4):
                positions = order[k:k+4]
                packet = (positions[0]//packet_width)*packet_width
                for normal in NORMALS:
                    proposals += 1
                    step = projection(errors,positions,normal)
                    if step is None:
                        continue
                    undo = inverse_step(step,route,lattice)
                    if undo is None:
                        continue
                    destinations = [[row[i]-h*d for i,h in zip(positions,normal,strict=True)]
                                    for row,d in zip(current,undo,strict=True)]
                    if any(not (source_limits[f][packet][0] <= v <= source_limits[f][packet][1]
                                and native_value(v,source_shift-133))
                           for f,row in enumerate(destinations) for v in row):
                        continue
                    amended = [[row[i]-h*d for i,h in zip(positions,normal,strict=True)]
                               for row,d in zip(errors,step,strict=True)]
                    if any(not (lower_upper[f][i][0] <= v <= lower_upper[f][i][1]
                                and term_limits[f][packet][0]*lattice <= v + encoded[f][i] <= term_limits[f][packet][1]*lattice)
                           for f,row in enumerate(amended) for i,v in zip(positions,row,strict=True)):
                        continue
                    inside += 1
                    changed = np.asarray(step,dtype=float)[:,None]*np.asarray(normal)/(unit*lattice)
                    outputs = tuple(out-sum(a[:,positions] @ d for a,d in zip(branch,changed,strict=True))
                                    for out,branch in zip(current_outputs,weights,strict=True))
                    new_score = objective(outputs)
                    if new_score[-1] <= score[-1] + 1e-13:
                        continue
                    for f,(row,value) in enumerate(zip(current,errors,strict=True)):
                        for i,x,e in zip(positions,destinations[f],amended[f],strict=True):
                            row[i], value[i] = x,e
                            fitted_terms[f][i]=(e+encoded[f][i])//lattice
                    current_outputs,score = outputs,new_score
                    accepted += 1
    rebuilt = term_rows(tuple(tuple(row) for row in current),route)
    assert rebuilt == tuple(tuple(row) for row in fitted_terms)
    assert tuple(code_source(row,fmt) for row in rebuilt)==original_codes
    assert packet_extrema(tuple(tuple(row) for row in current),spans)[0]==source_limits
    assert packet_extrema(rebuilt,spans)[0]==term_limits
    assert invariant(errors,groups)==invariant(residuals,groups)
    final = objective(tuple(product_vector(branch,np.asarray(rebuilt,dtype=float)/unit) for branch in weights))
    np.testing.assert_allclose(final,score,rtol=2e-10,atol=1e-13)
    edits = [(frame, lane, old, new) for frame,(original,changed) in enumerate(zip(raw,current,strict=True))
             for lane,(old,new) in enumerate(zip(original,changed,strict=True)) if old != new]
    return dict(original=start, final=final, proposals=proposals, cell_valid=inside, accepted=accepted,
                unconstrained_rotation_slope_at_1_over_8=local_slope, raw_edits=edits)


def controls():
    keys=((0,1,2,3),)
    rows=((7,3,4,0),(1,3,11,1),(2,2,0,0),(-8,0,0,0))
    count=0
    for normal in NORMALS:
        step=projection(rows, keys[0], normal)
        if step is not None:
            after=tuple(tuple(v-a*h for v,h in zip(row,normal,strict=True)) for row,a in zip(rows,step,strict=True))
            assert invariant(after,keys)==invariant(rows,keys)
            assert projection(after,keys[0],normal)==tuple(-x for x in step)
            count+=1
    for v in range(-32,33):
        raw=(v,2*v-3,v-8,7-v)
        transformed=tuple(sum(a*b for a,b in zip(row,raw,strict=True)) for row in INPUT)
        assert inverse_step(transformed,'temporal-winograd',1)==raw
        assert inverse_step(tuple(2*x for x in transformed),'temporal-winograd',2)==raw
        count+=2
    rng = np.random.default_rng(20261217)
    for _ in range(24):
        a, e = rng.integers(-5,6,size=(2,4,8)).astype(float)
        ac, ec = (v-v.mean(axis=1,keepdims=True) for v in (a,e))
        skew = (ac.T @ ec - ec.T @ ac)/2
        assert np.isclose(skew_energy(a,e),np.sum(skew*skew),rtol=1e-12)
        assert np.allclose(skew @ np.ones(a.shape[1]),0.,atol=1e-12)
        assert np.isclose(np.sum(skew*(ac.T @ ec)),np.sum(skew*skew),rtol=1e-12)
        count += 1
    return count
