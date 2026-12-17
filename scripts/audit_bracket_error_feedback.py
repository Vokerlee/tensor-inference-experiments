"""Compare legal feedback encodings and weight-difference error certificates."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import frexp, ldexp, sqrt
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import FORMATS, encode, packets
from bracket_error_feedback import (
    SignedPath, block_paths, difference_maps, feedback, packet_brackets, prefix_states,
)
from coordinate_protection import conditioned_chord
from contrast_operand_lowering import quantize
from learned_rank_geometry_inputs import gemm, wan
from ltx_norm2_lowering_comparison import EPSILON, compare, energy
from paired_activation_metric import prepare


PROFILES = (("native", 32), ("sign", 32), ("nearest", 32), ("nearest", 8))
TOLERANCES = (8, 16, 32, 64, 128)


def spectral(matrix):
    if not matrix.size or not np.any(matrix):
        return 0.0
    exponent = frexp(float(np.max(np.abs(matrix))))[1]
    return ldexp(prepare(np.ldexp(matrix, -exponent), ()).spectral_upper, 2*exponent)


def controls():
    checked = 0
    paths = (SignedPath((1, 0, 3, 2), (1, -1, 1, 1)),)
    weights = np.asarray([[1, 2, 0, -3], [3, -1, 1, 4]])
    delta, last = difference_maps(weights, paths)
    for x, widths in product(product(range(1, 4), repeat=4), ((4, 4, 4, 4), (4, 8, 4, 8))):
        raw = tuple(-value if i%2 else value for i, value in enumerate(x))
        brackets = tuple((0, step) if value > 0 else (-step, 0)
                         for value, step in zip(raw, widths, strict=True))
        packed, states = feedback(raw, brackets, paths)
        assert all(q in endpoints for q, endpoints in zip(packed, brackets, strict=True))
        interior, terminal = prefix_states(raw, packed, paths)
        diff = np.asarray(packed)-raw
        assert np.array_equal(weights @ diff, delta @ interior + last @ terminal)
        assert abs(terminal[0]) <= sum(set(widths))/2
        assert states["fixed_error"] == 0
        # The independent segmented prefix form produces the same legal bit.
        totals = Counter()
        for lane, sign in zip(paths[0].lanes, paths[0].signs, strict=True):
            lower, upper = brackets[lane]
            gap = upper-lower
            prior = (2*totals[gap]+gap)//(2*gap)
            totals[gap] += raw[lane]-lower if sign > 0 else upper-raw[lane]
            after = (2*totals[gap]+gap)//(2*gap)
            assert packed[lane] == (upper if (after > prior) == (sign > 0) else lower)
        checked += 1
    # Positive feedback can increase the individual quantization error
    # yet cancel it under an equal-column receiver.
    raw = (3, 3)
    brackets = ((0, 8), (0, 8))
    packed, _ = feedback(raw, brackets, (SignedPath((0, 1), (1, 1)),))
    assert packed == (0, 8) and abs(sum(packed)-sum(raw)) == 2
    # Uniform residues modulo an odd step give independent centered states.
    # Enumerate their product law and check the predicted receiving energy.
    finite = np.asarray([[1, 2, -1], [3, 0, 1]])
    trace = (SignedPath((0, 1, 2), (1, -1, 1)),)
    diff, boundary = difference_maps(finite, trace)
    realized = 0
    for raw_row in product(range(5), repeat=3):
        packed_row, _ = feedback(raw_row, tuple((0, 5) if x else (0, 0) for x in raw_row), trace)
        vector = finite @ (np.asarray(packed_row)-raw_row)
        realized += int(vector @ vector)
    variance = 2
    assert realized == 5**3*variance*(np.sum(diff**2)+np.sum(boundary**2))
    return checked + 2


def prepare_heads(weights, spans, paired):
    block = weights.shape[0] // 2
    results = []
    shared = block_paths(weights, spans, 32, "nearest") if paired else None
    heads = range(2) if paired else range(1)
    for head in heads:
        if paired:
            kept = slice(head*block, (head+1)*block)
            tail = slice((1-head)*block, (2-head)*block)
        else:
            kept = slice(0, 0)
            tail = slice(None)
        w = weights[tail]
        base = spectral(w)
        total_weight_energy = float(np.sum(w*w))
        assert total_weight_energy > 0
        configured = {f"{mode}/{size}": block_paths(w, spans, size, mode) for mode, size in PROFILES}
        if shared is not None:
            configured["shared/32"] = shared
        options = {}
        for key, paths in configured.items():
            delta, boundary = difference_maps(w, paths)
            cap_d, cap_b = spectral(delta), spectral(boundary)
            options[key] = dict(paths=paths, delta=delta, boundary=boundary,
                                caps=(cap_d, cap_b), blocks=len(paths),
                                uniform_energy_ratio=float((np.sum(delta*delta)+np.sum(boundary*boundary))
                                                           / total_weight_energy),
                                uniform_ratio_no_boundary=float(np.sum(delta*delta)/total_weight_energy),
                                crossed=sum(lane != native
                                            for native, lane in enumerate(
                                                i for group in paths for i in group.lanes)))
        results.append((kept, tail, w, base, options))
    return results


def row_outcomes(reference, decoded, shift, scale, w, base_cap, weights, bias, want, kept, tail, program, paired,
                 repair=False):
    unit = ldexp(1.0, -shift)/scale
    error = np.asarray(tuple(y-x for x,y in zip(reference, decoded, strict=True)), dtype=float)*unit
    residual_energy = energy(error)
    image = w @ error
    error_energy = energy(image)
    source_cap = base_cap*residual_energy
    assert error_energy <= source_cap*(1+1e-10)
    correction = None
    extra_issues = 0
    if program is not None:
        in_state, last = prefix_states(reference, decoded, program["paths"])
        interior = np.asarray(in_state, dtype=float)*unit
        terminal = np.asarray(last, dtype=float)*unit
        assert np.allclose(image, program["delta"] @ interior+program["boundary"] @ terminal,
                           rtol=2e-8, atol=1e-11)
        a,b = program["caps"]
        if repair:
            packed_boundary = tuple(value for start in range(0, len(last), 256)
                                    for value in quantize(last[start:start+256], 8))
            reconstructed = np.asarray(packed_boundary, dtype=float)*unit
            correction = program["boundary"] @ reconstructed
            image -= correction
            error_energy = energy(image)
            terminal -= reconstructed
            source_cap = (sqrt(source_cap) + sqrt(energy(correction)))**2
            extra_issues = -(-len(last)//256)
            assert np.allclose(image, program["delta"] @ interior+program["boundary"] @ terminal,
                               rtol=2e-8, atol=1e-11)
        change_cap = (sqrt(a*energy(interior))+sqrt(b*energy(terminal)))**2
        assert error_energy <= change_cap*(1+1e-10)
    else:
        change_cap = source_cap
    mixed = (weights @ (np.asarray(decoded, dtype=float)*unit))+bias
    if correction is not None:
        mixed[tail] -= correction
    mixed[kept] = want[kept]
    assert np.allclose(mixed[tail]-want[tail], image, rtol=2e-8, atol=1e-11)
    if paired:
        fixed = energy(want[kept])+len(want)*EPSILON
        tail_energy = energy(mixed[tail])
        exact = compare(want, mixed)[1]/len(want)
        scores = dict(rne_form=conditioned_chord(fixed, tail_energy, source_cap),
                      difference=conditioned_chord(fixed, tail_energy, change_cap),
                      oracle=conditioned_chord(fixed, tail_energy, error_energy))
        decision = {str(cut): {key: bool(score <= 1/cut**2) for key,score in scores.items()}
                    | {"actual": bool(exact <= 1/cut**2)} for cut in TOLERANCES}
    else:
        observed = sqrt(energy(mixed))
        reference_norm = energy(want)
        exact = error_energy/reference_norm
        scores = dict(rne_form=source_cap, difference=change_cap, oracle=error_energy)
        decision = {str(cut): {key: bool((cut+1)*sqrt(score) <= observed) for key,score in scores.items()}
                    | {"actual": bool(exact <= 1/cut**2)} for cut in TOLERANCES}
    assert all(v["actual"] or not any(v.values()) for v in decision.values())
    result = dict(actual_rms=sqrt(exact), residual_energy=residual_energy, actual_error=error_energy,
                  source_cap=source_cap, difference_cap=change_cap, decisions=decision)
    if repair:
        result.update(boundary_terms=program["blocks"], extra_k256_issues=extra_issues)
    return result


def test(case, paired):
    spans = packets(case)
    exponent = frexp(float(np.max(np.abs(case.weights))))[1]
    weights = np.ldexp(case.weights, -exponent)
    heads = prepare_heads(weights, spans, paired)
    rows = []
    for index, raw in enumerate(case.inputs):
        scale = max(1.0, float(max(map(abs, raw))))
        bias = case.bias/(scale*2.0**exponent)
        wanted = weights @ (np.asarray(raw, dtype=float)/scale) + bias
        for name in FORMATS:
            true, codes, _, shift, _ = encode(raw, spans, [()] * len(spans), name)
            reference, brackets, expected = packet_brackets(raw, spans, name)
            assert true == reference and shift == expected
            assert all(lo <= code <= hi for code,(lo,hi) in zip(codes, brackets, strict=True))
            for head, (kept, tail, w, base, programs) in enumerate(heads):
                options = {"rne": row_outcomes(reference, codes, shift, scale, w, base, weights,
                                                bias, wanted, kept, tail, None, paired)}
                for label, program in programs.items():
                    candidate, state = feedback(reference, brackets, program["paths"])
                    candidate_result = row_outcomes(reference, candidate, shift, scale, w, base, weights,
                                                    bias, wanted, kept, tail, program, paired)
                    candidate_result["overhead"] = state
                    candidate_result["overhead"].update(
                        blocks=program["blocks"], permuted_positions=program["crossed"],
                        uniform_energy_ratio=program["uniform_energy_ratio"],
                        uniform_ratio_no_boundary=program["uniform_ratio_no_boundary"],
                        changed_codes=sum(a != b for a,b in zip(codes, candidate, strict=True)))
                    if label == "nearest/32":
                        neutral = row_outcomes(reference, codes, shift, scale, w, base, weights,
                                               bias, wanted, kept, tail, program, paired)
                        options["rne-difference"] = neutral
                    if label in ("nearest/32", "shared/32"):
                        options[f"{label}-boundary-int8"] = row_outcomes(
                            reference, candidate, shift, scale, w, base, weights, bias, wanted,
                            kept, tail, program, paired, repair=True)
                    options[label] = candidate_result
                rows.append(dict(identity=case.identity, route=case.route, row=index, format=name,
                                 head=head, paired=paired, options=options))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    checked = controls()
    rows = [row for case in wan(outputs=256) for row in test(case, True)]
    rows.extend(row for case in gemm() if case.receiver == "local" for row in test(case, False))
    counts = Counter()
    for row in rows:
        for label, result in row["options"].items():
            for cut, options in result["decisions"].items():
                for bound, passed in options.items():
                    key = f"{row['route']}/{row['format']}/{label}/{cut}/{bound}"
                    counts[key] += passed
    report = dict(controls=checked, records=rows, counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(gzip.compress(
        json.dumps(report, allow_nan=False).encode(),mtime=0))
    print(checked, "exact feedback controls;", len(rows), "learned input/format/receiver rows.")


if __name__ == "__main__":
    main()
