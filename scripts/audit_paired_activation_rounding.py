"""Replay paired activation rounding across fixed matrix and convolution maps."""

import argparse
from bisect import bisect_left
import gzip
from itertools import product
import json
from math import frexp, ldexp
from pathlib import Path

import numpy as np

from contrast_operand_lowering import cover, quantize
from dyadic_activation_codebook import E2M1, E4M3FN
from learned_rank_geometry_inputs import gemm, sana, wan
from ltx_norm2_lowering_comparison import EPSILON, compare, energy
from normalized_coordinate_repair import Observed
from paired_activation_metric import locate_pairs, prepare
from paired_activation_rounding import (bracket_cover, nearest_brackets, nearest_dyadic_pair,
                                        nearest_pair, neighbors, pair_energy)


FORMATS = ("int4", "int8", "e2m1", "e4m3")
DIVISORS = (8, 16, 32, 64, 128)


def controls():
    checked = 0
    for step, cap, signed in product((4, 8), (2, 4), (-3, -2, -1, 1, 2, 3)):
        raw = range(-cap*step-step//2, cap*step+step//2+1)
        for x, y in product(raw, repeat=2):
            a, b = nearest_pair(x, y, step, cap, signed)
            assert a % step == b % step == 0 and abs(a) <= cap*step and abs(b) <= cap*step
            actual = pair_energy(a-x, b-y, signed)
            brute = min(pair_energy(i-x, j-y, signed)
                        for i,j in product(neighbors(x, step, cap), neighbors(y, step, cap)))
            assert actual == brute
            if max(abs(x), abs(y)) <= cap*step:
                assert actual*(4+abs(signed)) <= 8*step**2
                if step == 4:
                    unrestricted = min(pair_energy(i-x, j-y, signed) for i,j in product(
                        range(-cap*step, cap*step+1, step), repeat=2))
                    assert actual == unrestricted
            checked += 1
    point = (49, 49, 100)
    actual = nearest_pair(*point[:2], 100, 7, 3)
    assert sum(actual) == 100
    correct = (98., 100.)
    assert compare(correct, (sum(actual), 100.))[1] < compare(correct, (0., 100.))[1]/1000
    # Unequal steps don't inherit the common-step implementation.
    x, y = 2, 3
    assert nearest_brackets(x, y, 3, (0, 4), (0, 7), (0, 0)) == (4, 0)
    checked += 2
    for p,q,signed in product((2,4,8,16), (2,4,8,16), (-3,-2,-1,1,2,3)):
        for x,y in product(range(p+1),range(q+1)):
            a = p if 2*x > p else 0
            b = q if 2*y > q else 0
            first, second = (0,p) if 0 < x < p else (a,), (0,q) if 0 < y < q else (b,)
            exact = nearest_brackets(x,y,signed,first,second,(a,b))
            dyadic = nearest_dyadic_pair(x,y,signed,first,second,(a,b))
            assert exact == dyadic
            checked += 1
    assert nearest_dyadic_pair(4,3,3,(0,8),(0,4),(0,4)) == (8,0)
    checked += 1
    for p,q,signed in product((4,8,16,32), (4,8,16,32), (-3,-2,-1,1,2,3)):
        for x,y in product(range(p+1),range(q+1)):
            a,b = nearest_brackets(x,y,signed,(0,p),(0,q),(0,0))
            assert pair_energy(a-x,b-y,signed)/4 <= bracket_cover(max(p,q),min(p,q),signed)+1e-12
            checked += 1
    return checked


def packets(case):
    spans = []
    base = 0
    for width in case.scale_groups or (len(case.inputs[0]),):
        end = base+width
        spans.extend((position, min(position+256, end)) for position in range(base, end, 256))
        base = end
    assert base == len(case.inputs[0])
    return tuple(spans)


def brackets(values, level):
    index = bisect_left(level, values)
    if level[index] == values or index == 0:
        return (level[index],)
    return level[index-1], level[index]


def encode(raw, spans, by_packet, name):
    floats = {"e2m1": E2M1, "e4m3": E4M3FN}
    codebook = floats.get(name)
    if codebook is not None:
        base, lattice, scales = codebook.packet_row(raw, spans)
        reference = tuple(value << lattice for value in raw)
        paired = list(base)
        peak_ceiling = [0., 0., 0.]
        bracket_ceiling = [0., 0., 0.]
        for (lo, hi), pairs, scale in zip(spans, by_packet, scales, strict=True):
            positive = tuple(code << (scale-codebook.fraction_bits+lattice) for code in codebook.codes)
            levels = tuple(-value for value in reversed(positive[1:])) + positive
            peak = max(map(abs, reference[lo:hi]))
            edge = bisect_left(positive, peak)
            biggest = positive[edge]-positive[edge-1] if edge else 0
            active = tuple(brackets(value, levels) for value in reference[lo:hi])
            gaps = tuple(upper[-1]-upper[0] for upper in active)
            coarse = (hi-lo)*biggest**2/4
            local = sum(gap**2 for gap in gaps)/4
            peak_ceiling[0] += coarse
            peak_ceiling[1] += coarse
            peak_ceiling[2] += coarse
            bracket_ceiling[0] += local
            bracket_ceiling[1] += local
            bracket_ceiling[2] += local
            for i, j, signed in pairs:
                paired[i], paired[j] = nearest_dyadic_pair(
                    reference[i], reference[j], signed, active[i-lo], active[j-lo], (base[i], base[j]))
                a,b = sorted((gaps[i-lo],gaps[j-lo]), reverse=True)
                peak_ceiling[1] += biggest**2*abs(signed)/8
                peak_ceiling[2] += (2/(4+abs(signed))-.5)*biggest**2
                bracket_ceiling[1] += abs(signed)*a*b/8
                bracket_ceiling[2] += bracket_cover(a,b,signed)-(a*a+b*b)/4
        return reference, base, tuple(paired), lattice, {
            "metadata_only": tuple(peak_ceiling), "bracket_only": tuple(bracket_ceiling),
        }

    bits = int(name[3:])
    limit = (1 << (bits-1))-1
    base, revised = [], []
    grid_ceiling = [0., 0., 0.]
    for (lo, hi), pairs in zip(spans, by_packet, strict=True):
        row = raw[lo:hi]
        step = 1 << cover(row, bits)
        original = quantize(row, bits)
        paired = list(original)
        ordinary = max(map(abs, row)) <= limit*step
        identity = (hi-lo)*step**2/4
        rne_metric = repaired_metric = identity
        for i, j, signed in pairs:
            a, b = i-lo, j-lo
            paired[a], paired[b] = nearest_pair(row[a], row[b], step, limit, signed)
            rne_metric += step**2 * abs(signed)/8
            repaired_metric += (2/(4+abs(signed))-.5)*step**2 if ordinary else step**2*abs(signed)/8
        base.extend(original)
        revised.extend(paired)
        for index, value in enumerate((identity, rne_metric, repaired_metric)):
            grid_ceiling[index] += value
    return raw, tuple(base), tuple(revised), 0, {"metadata_only": tuple(grid_ceiling)}


def spectral_geometry(case, spans):
    shift = frexp(float(np.max(np.abs(case.weights))))[1]
    weights = np.ldexp(case.weights, -shift)
    bias = np.ldexp(case.bias, -shift)
    # The metric affects the source encoder; no weight or payload permutation.
    pairs = {mode: locate_pairs(weights, spans, window)
             for mode, window in (("adjacent", 2), ("window8", 8))}
    metrics = {mode: prepare(weights, layout) for mode, layout in pairs.items()}
    plain = prepare(weights, ())
    packet_pairs = {mode: tuple(tuple((a,b,c) for a,b,c in layout if lo <= a < hi)
                                for lo,hi in spans) for mode,layout in pairs.items()}
    for mode, entries in packet_pairs.items():
        assert sum(map(len, entries)) == len(pairs[mode])
        assert all(lo <= i < j < hi for (lo, hi), group in zip(spans, entries, strict=True) for i,j,_ in group)
    return weights, bias, plain, metrics, packet_pairs


def quality(y, reference, error_radius_sq):
    signal, sse, _, _ = compare(reference, y)
    norm_sq = energy(y)
    observed = Observed(len(y), EPSILON, 0., norm_sq, error_radius_sq, len(y))
    return dict(relative_sse=sse/signal if signal else None,
                admissions=[k for k in DIVISORS if observed.gap(0., 0., 1/k**2) < -1e-12],
                realized=[k for k in DIVISORS if signal and sse*k**2 <= signal])


def reference_probe_floors(weights, bias, raw, scale, rows):
    """Signed scalar products give a common lower norm bound for all encoders."""
    prepared_rows = weights[rows]
    predicted = prepared_rows @ np.asarray(raw, dtype=float) + bias[rows]
    total_magnitude = np.abs(prepared_rows) @ np.abs(np.asarray(raw, dtype=float)) + np.abs(bias[rows])
    unit = np.finfo(np.float64).eps / 2
    gamma = (len(raw)+3)*unit / (1-(len(raw)+3)*unit)
    lower_magnitudes = np.maximum(0., np.abs(predicted)-2*gamma*total_magnitude)/scale
    return {str(k): energy(lower_magnitudes[:k])*(1-1e-14)
            for k in (1, min(4,len(rows)))}


def early_admissions(radius_sq, floors, channels):
    eta = channels*EPSILON
    return {name: [k for k in DIVISORS
                   if radius_sq < (mass/k**2)*(1-mass/(4*k**2*(mass+eta)))*(1-1e-14)]
            for name,mass in floors.items()}


def assess(case):
    spans = packets(case)
    weights, bias, plain, profiles, packet_pairs = spectral_geometry(case, spans)
    rows = []
    indices = sorted(range(weights.shape[0]), key=lambda k: (-energy(weights[k]),k))[:4]
    for fmt in FORMATS:
        for index, raw in enumerate(case.inputs):
            results = {}
            reference = weights @ np.asarray(raw, dtype=float) + bias
            denominator = max(1., float(max(map(abs, raw))))
            floors = reference_probe_floors(weights, bias, raw, denominator, indices)
            assert all(floor <= energy(reference/denominator)*(1+1e-14) for floor in floors.values())
            for mode, profile in profiles.items():
                source, base, selected, lattice, windows = encode(raw, spans, packet_pairs[mode], fmt)
                ds = tuple(y-x for y,x in zip(base, source, strict=True))
                dq = tuple(y-x for y,x in zip(selected, source, strict=True))
                assert profile.residual_energy(dq) <= profile.residual_energy(ds)
                candidate = weights @ np.ldexp(np.asarray(base, dtype=float), -lattice) + bias
                rounded = weights @ np.ldexp(np.asarray(selected, dtype=float), -lattice) + bias
                unit = ldexp(1., -lattice)/denominator
                radii = [plain.spectral_upper*sum(d**2 for d in ds)*unit**2,
                         profile.spectral_upper*profile.residual_energy(ds)*unit**2,
                         profile.spectral_upper*profile.residual_energy(dq)*unit**2]
                cert = (plain.spectral_upper, profile.spectral_upper, profile.spectral_upper)
                bounds = {name: tuple(v*w*unit**2 for v,w in zip(cert,windows[name],strict=True))
                          for name in windows}
                assert all(lo <= hi*(1+1e-12) for bound in bounds.values()
                           for lo,hi in zip(radii,bound,strict=True))
                energies = (energy((candidate-reference)/denominator), energy((rounded-reference)/denominator))
                assert energies[0] <= min(radii[:2])*(1+1e-10) and energies[1] <= radii[2]*(1+1e-10)
                r = tuple(reference/denominator)
                replay = [quality(tuple(y/denominator),r,cap)
                          for y,cap in zip((candidate,candidate,rounded),radii,strict=True)]
                assert all(set(m["admissions"]) <= set(m["realized"]) for m in replay)
                for record,cap in zip(replay,radii,strict=True):
                    record["before_issue"] = early_admissions(cap, floors, len(r))
                    assert all(set(counts) <= set(record["realized"]) for counts in record["before_issue"].values())
                for name in floors:
                    assert set(replay[1]["before_issue"][name]) <= set(replay[2]["before_issue"][name])
                for name,bound in bounds.items():
                    for record,y,ceiling in zip(replay, (candidate,candidate,rounded), bound, strict=True):
                        record[name] = quality(tuple(y/denominator),r,ceiling)["admissions"]
                results[mode] = dict(caps=radii, energy=energies, cover_caps=bounds["metadata_only"],
                                     bracket_caps=bounds.get("bracket_only",()),
                                     metrics=replay, flips=sum(a!=b for a,b in zip(base,selected,strict=True)),
                                     delta_nonzero=sum(x!=0 for x in selected)-sum(x!=0 for x in base))
            rows.append(dict(format=fmt, row=index, results=results, reference_floors=floors))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver,
                outputs=weights.shape[0], columns=weights.shape[1], packets=len(spans), probe_rows=indices,
                profiles={mode: dict(cap=value.spectral_upper, pairs=value.pairs)
                          for mode,value in profiles.items()}, identity_cap=plain.spectral_upper, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    geometries = [next(gemm()), *wan(), *(case for case in sana() if case.receiver == "local")]
    report = dict(controls=checks, cases=[assess(case) for case in geometries])
    assert len(report["cases"]) == 103
    assert sum(len(c["rows"]) for c in report["cases"]) == 624
    args.output.resolve().relative_to(Path.cwd()/"results")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Checked {checks} exact grid controls and 624 format rows across 103 geometries.", flush=True)


if __name__ == "__main__":
    main()
