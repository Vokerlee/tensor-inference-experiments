"""Search real quantizer cells with decoded codes and a protected wide panel fixed."""

import argparse
import gzip
from hashlib import sha256
import json
from math import frexp
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import encode, packets
from contrast_operand_lowering import cover
from dyadic_activation_codebook import E4M3FN
from learned_rank_geometry_inputs import wan
from ltx_norm2_lowering_comparison import EPSILON, compare, energy
from measured_residual_ambiguity import compatible_alternatives, unresolved_direction
from measured_residual_correction import prepare, singular_basis
from protected_cell_geometry import controls, coordinate_envelope, optimize
from protected_cell_raw_frames import restrict as restrict_raw_frames, verify as verify_raw_frames
from protected_cell_raw_frames import preimage_controls
from protected_normalization_radius import point_limit
from quantizer_cell_support import signed_cell


FORMATS = ("int8","e4m3")
DIVISORS = (8,16,32,64)
PANEL = 128
RANKS = (16,96)


def bounds(raw, spans, fmt, unit):
    source, code, _, shift, _ = encode(raw, spans, [()]*len(spans), fmt)
    signed = [1]*len(raw)
    if fmt == "int8":
        lo, hi = signed_cell(source, code, 8, spans, signed, False)
    else:
        lo, hi = E4M3FN.signed_cells(source, code, spans, signed, shift)
    lattice = 1<<shift
    scaled = unit*lattice
    residue = np.asarray([a-b for a,b in zip(code,source,strict=True)],dtype=float)/scaled
    lower,upper = np.asarray(lo,dtype=float)/scaled,np.asarray(hi,dtype=float)/scaled
    for start,stop in spans:
        decoded = np.asarray(code[start:stop],dtype=float)/scaled
        raw_lo = min(raw[start:stop])/unit
        raw_hi = max(raw[start:stop])/unit
        lower[start:stop] = np.maximum(lower[start:stop],decoded-raw_hi)
        upper[start:stop] = np.minimum(upper[start:stop],decoded-raw_lo)
        original = np.asarray(raw[start:stop])
        for loc in (np.argmin(original),np.argmax(original)):
            idx = start+loc
            lower[idx] = upper[idx] = residue[idx]
    np.testing.assert_array_less(lower-1e-14,residue)
    np.testing.assert_array_less(residue,upper+1e-14)
    # Binary64 construction of raw packet endpoints can differ by one
    # last bit from the source lattice residual representation.
    lower = np.minimum(lower,residue)
    upper = np.maximum(upper,residue)
    return residue,lower,upper,np.asarray(code,dtype=float)/scaled


def verify_quantizer(raw, spans, fmt, decoded, candidate, unchanged, unit):
    """Independently round real alternatives and verify unchanged packet scale."""
    nearest = np.empty_like(candidate)
    ties = 0
    for lo,hi in spans:
        initial = np.asarray(raw[lo:hi],dtype=float)
        current = np.where(unchanged[lo:hi],initial,candidate[lo:hi]*unit)
        primary_peak = int(max(abs(initial)))
        np.testing.assert_allclose((min(initial),max(initial)),(min(current),max(current)),
                                   rtol=2e-13,atol=2e-12)
        if fmt == "int8":
            step = 2.0**cover(raw[lo:hi],8)
            nearest[lo:hi] = np.rint(current/step)*(step/unit)
        else:
            shift = E4M3FN.cover(primary_peak)
            levels = np.ldexp(np.asarray(E4M3FN.codes,dtype=float),shift)
            target = np.abs(current)
            high = np.minimum(np.searchsorted(levels,target),len(levels)-1)
            lower = np.maximum(high-1,0)
            a,b = target-levels[lower],levels[high]-target
            choose_high = (b<a) | ((a==b) & (high%2==0))
            nearest[lo:hi] = np.copysign(levels[np.where(choose_high,high,lower)]/unit,current)
            zeros = nearest[lo:hi]==0.
            np.testing.assert_array_equal(initial[zeros]<0,current[zeros]<0)
            ties += int(np.count_nonzero(a==b))
    np.testing.assert_allclose(nearest,decoded,rtol=2e-15,atol=0.)
    return ties


def named_witness(array):
    packed = np.asarray(array, dtype="<f8").tobytes()
    return packed,sha256(packed).hexdigest()


def measure(source,raw,unit,fmt,spans,weights,head,wide,observed,direction,program,frames):
    residual,lower,upper,codes = bounds(raw,spans,fmt,unit)
    tail = weights[~head]
    tail_response = program.response[~head]
    part = program.basis.T @ residual
    remaining = tail @ residual-tail_response @ part
    candidate = wide.copy()
    candidate[~head] += remaining
    revised,fit = optimize(residual,lower,upper,observed,weights,wide,candidate,head)
    other_source = codes-revised
    alternative_ref = weights@other_source
    alternative = weights@codes
    alternative[head] = alternative_ref[head]
    alternate_measure = program.basis.T @ revised
    alternative[~head] -= tail_response @ alternate_measure
    np.testing.assert_allclose(energy(revised),energy(residual),rtol=2e-9,atol=1e-15)
    np.testing.assert_allclose(alternate_measure,part,rtol=2e-8,atol=2e-10)
    np.testing.assert_allclose(alternative_ref[head],wide[head],rtol=2e-8,atol=2e-10)
    np.testing.assert_allclose(alternative,candidate,rtol=2e-8,atol=2e-10)
    independently = sqrt_error(alternative_ref,alternative)
    np.testing.assert_allclose(independently,fit["final"],atol=2e-11,rtol=2e-8)
    ties = verify_quantizer(raw,spans,fmt,codes,other_source,revised==residual,unit)
    raw_fit = None
    raw_packed = None
    if frames is not None:
        verify_raw_frames(source,frames,256)
        raw_lo,raw_hi = restrict_raw_frames(residual,lower,upper,frames,256)
        raw_revised,raw_fit = optimize(residual,raw_lo,raw_hi,observed,weights,wide,candidate,head)
        raw_candidate_source = codes-raw_revised
        verify_raw_frames(raw_candidate_source,frames,256)
        raw_fit["verified_ties"] = verify_quantizer(raw,spans,fmt,codes,raw_candidate_source,
                                                   raw_revised==residual,unit)
        raw_reference = weights@raw_candidate_source
        np.testing.assert_allclose(energy(raw_revised),energy(residual),rtol=2e-9,atol=1e-15)
        np.testing.assert_allclose(program.basis.T@raw_revised,part,rtol=2e-8,atol=2e-10)
        np.testing.assert_allclose(raw_reference[head],wide[head],rtol=2e-8,atol=2e-10)
        np.testing.assert_allclose(sqrt_error(raw_reference,candidate),raw_fit["final"],atol=2e-11,rtol=2e-8)
        raw_packed,raw_fit["witness_sha256"] = named_witness(raw_revised)
        raw_fit["flips"] = [k for k in DIVISORS if raw_fit["base"]*k<=1<raw_fit["final"]*k]
    outer = coordinate_envelope(residual,lower,upper,observed,tail,remaining)
    known = energy(wide[head])+len(wide)*EPSILON
    bound = point_limit(known,outer)**.5
    assert independently <= bound+1e-10
    ambient = compatible_alternatives(source,residual,wide,weights,head,observed,direction,program)
    loose = max(z["squared_rms"] for z in ambient)**.5
    packed,digest = named_witness(revised)
    return packed,raw_packed,dict(**fit,cell_energy_bound=outer,cell_chord_bound=bound,ambient=loose,
                       raw_frames=raw_fit,
                       verified_ties=ties, flips=[k for k in DIVISORS if fit["base"]*k<=1<fit["final"]*k],
                       witness_sha256=digest,terms=len(raw))


def sqrt_error(reference,candidate):
    return (compare(reference,candidate)[1]/len(reference))**.5


def study():
    records = []
    witnesses = bytearray()
    for case in wan(outputs=2*PANEL,raw_frames=True):
        slots = packets(case)
        exponent = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights,-exponent)
        head = (np.arange(2*PANEL)<PANEL)
        head_basis = singular_basis(weights[head])
        errors = weights.copy()
        errors[head] = 0.
        basis = singular_basis(errors)
        for rank in RANKS:
            program = prepare(errors,basis[:,:rank])
            observed,direction = unresolved_direction(weights[~head],head_basis,program.basis)
            for index,raw in enumerate(case.inputs):
                unit = max(1.,float(max(map(abs,raw))))
                source = np.asarray(raw,dtype=float)/unit
                wide = weights@source
                frames = np.asarray(case.raw_frames[index],dtype=float)/unit if case.route=="winograd" else None
                for fmt in FORMATS:
                    packed,extra,data = measure(source,raw,unit,fmt,slots,weights,head,wide,observed,
                                                direction,program,frames)
                    records.append(dict(identity=case.identity, row=index, route=case.route,format=fmt,
                                        rank=rank,witness_offset=len(witnesses),**data))
                    witnesses.extend(packed)
                    if extra is not None:
                        data["raw_frames"]["witness_offset"] = len(witnesses)
                        witnesses.extend(extra)
    assert len(records) == 48
    return records,witnesses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    checks = controls()
    lattice_controls = preimage_controls()
    results,witnesses = study()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(dict(records=results,controls=checks,lattice_controls=lattice_controls),allow_nan=False).encode(),mtime=0))
    (args.output/"residual-witnesses.bin").write_bytes(witnesses)
    for route in ("im2col","winograd"):
        cases = [x for x in results if x["route"] == route]
        print(route, "accepted", sum(x["accepted"] for x in cases),
              "flips", {k:sum(k in x["flips"] for x in cases) for k in DIVISORS},flush=True)
    print(f"Verified {len(results)} matched cell alternatives and {checks} geometry controls.",flush=True)
    print(f"Checked {lattice_controls} exact fixed-exponent inverse controls.",flush=True)


if __name__ == "__main__":
    main()
