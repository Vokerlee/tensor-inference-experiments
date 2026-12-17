"""Replay equal-rate finite metadata with fixed and decoded receiver actions."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import frexp, ldexp
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_protected_native_cell import PANEL, archive, decode_witness, rms
from learned_rank_geometry_inputs import wan
from measured_residual_correction import singular_basis
from protected_metadata_allocation import controls, first_difference, separate_pairs, spectral_bits
from protected_native_cell import (STEPS, compatible_native, integer_projections, original_cells,
                                   prepare_integer_probes, terms_at, unsigned_tag)
from protected_normalization_radius import point_limit


NATIVE = Path(__file__).resolve().parents[1]/"reports/statistics/2026-12-17-protected-native-cell"
RESOLUTIONS = (4,6,8,10)
DIVISORS = (16,32)



def exact_word_chord(source, exact_projection_energy, eigen, rank):
    """The finest-word bound in the fixed source-sphere certificate."""
    residual = max(0.,source[0]-exact_projection_energy)
    return point_limit(source[1],eigen[rank]*residual)**.5


def refinement_floor(source, bits, eigen, errors, rank):
    """Lower bound on the best exact-word certificate from the coarse message."""
    (energy_tag,head_tag,bins),steps,_ = bin_word(source,(bits,)*rank,bits)
    energy_low = ldexp(energy_tag[1],energy_tag[0]-bits)
    energy_high = ldexp(energy_tag[1]+1,energy_tag[0]-bits)
    floor_high = ldexp(head_tag[1]+1,head_tag[0]-bits)
    left = np.asarray(bins)*steps
    radius = np.maximum(abs(left),abs(left+steps)) + errors*np.sqrt(energy_high)
    tail = eigen[rank]*max(0.,energy_low-float(radius@radius))
    return point_limit(floor_high,tail)**.5


def refinement_profile(source, exact_projection_energy, eigen, errors, rank):
    ideal = exact_word_chord(source,exact_projection_energy,eigen,rank)
    out = {}
    for coarse in (2,4,6,8):
        limit = refinement_floor(source,coarse,eigen,errors,rank)
        assert limit <= ideal+2e-10
        out[str(coarse)] = dict(lower=limit, never=[d for d in (8,16,32,64) if limit*d>1])
    return dict(ideal=ideal,limits=out)

def native_records():
    manifest = json.loads((NATIVE/"index.json").read_bytes())
    raw = (NATIVE/"evidence.zip").read_bytes()
    item, = [entry for entry in manifest["files"] if entry["archive"]=="evidence.zip"]
    assert item["sha256"]==sha256(raw).hexdigest() and item["bytes"]==len(raw)
    with ZipFile(BytesIO(raw)) as archive_file:
        records = json.loads(gzip.decompress(archive_file.read("report.json.gz")))["records"]
    return {(json.dumps(x["identity"]),x["row"],x["route"],x["rank"],x["format"]): x for x in records}


def payload_bits(fields, scalar):
    # Both scalar exponents and the projection signs are charged.
    return sum(fields)+len(fields)+2*(scalar+8)


def measures(reference, residual, projection, target, response):
    energy = float(residual@residual)
    floor = float(reference[:PANEL]@reference[:PANEL])+len(reference)*1e-8
    exact = rms(reference,np.concatenate((reference[:PANEL],target-response@projection)))
    return energy,floor,projection,exact


def bin_word(source, fields, scalar):
    energy,floor,projection,_ = source
    energy_tag = unsigned_tag(energy,scalar)
    floor_tag = unsigned_tag(floor,scalar)
    phase = -(-energy_tag[0]//2)
    steps = np.ldexp(np.ones(len(fields)),phase-np.asarray(fields))
    bins = np.floor(projection/steps).astype(int)
    limits = np.left_shift(1,np.asarray(fields))
    assert np.all((-limits<=bins) & (bins<limits))
    decoded = (bins+.5)*steps
    return (energy_tag,floor_tag,tuple(map(int,bins))),steps,decoded


def bound(word, step, decoded, eigen, scalar, errors):
    energy_tag,floor_tag,bins = word
    energy = ldexp(energy_tag[1]+1,energy_tag[0]-scalar)
    floor = ldexp(floor_tag[1],floor_tag[0]-scalar)
    uncertainty = errors*np.sqrt(energy)
    lower = np.asarray(bins)*step-uncertainty
    upper = lower+step+2*uncertainty
    cap = eigen[len(bins)]
    g1 = eigen[:len(bins)]*np.square(lower-decoded)-cap*np.square(lower)
    g2 = eigen[:len(bins)]*np.square(upper-decoded)-cap*np.square(upper)
    envelope = max(0.,float(cap*energy+np.maximum(g1,g2).sum()))
    return point_limit(floor,envelope)**.5


def evaluate(source, reference, fields, scalar, target, response, eigen, errors):
    word,steps,decoded = bin_word(source,fields,scalar)
    actual = rms(reference,np.concatenate((reference[:PANEL],target-response@decoded)))
    ceiling = bound(word,steps,decoded,eigen,scalar,errors)
    assert actual <= ceiling+3e-10
    return word,actual,ceiling


def alternatives(record, saved, packed, frames, unit, weights, response, direction, prepared):
    raw = terms_at(record["route"],frames)
    scale = max(1.,float(max(map(abs,raw))))
    cell = original_cells(raw,record["format"])
    codes,lattice,_,_,_ = cell
    narrow = np.asarray(codes,dtype=float)/(scale*(1<<lattice))
    source = np.asarray(raw,dtype=float)/scale
    target = weights[PANEL:]@narrow
    original = integer_projections(prepared,codes,raw,lattice,scale)
    baseline = weights@source
    first = measures(baseline,narrow-source,original,target,response)
    aim = decode_witness(narrow,frames,record["route"],packed,record,scale)
    out = []
    for fraction in STEPS:
        _,terms,edits,_ = compatible_native(frames,raw,aim,fraction,record["route"],record["format"],unit,cell)
        y = np.asarray(terms,dtype=float)/scale
        candidate = weights@y
        observed = integer_projections(prepared,codes,terms,lattice,scale)
        source_case = measures(candidate,narrow-y,observed,target,response)
        exact = float(np.linalg.norm(direction.T@(narrow-y)))
        out.append((fraction,edits,source_case,candidate,exact))
    return first,baseline,target,out


def opposite(first,second,divisor):
    return (divisor*first <= 1) != (divisor*second <= 1)


def oracle_requirements(first,second,scalar,divisor):
    if not opposite(first[3],second[3],divisor):
        return None
    tags = lambda x: (unsigned_tag(x[0],scalar),unsigned_tag(x[1],scalar))
    left,right = tags(first),tags(second)
    if left!=right:
        return None
    exponent = -(-left[0][0]//2)
    return tuple(first_difference(ldexp(float(a),-exponent),ldexp(float(b),-exponent))
                 for a,b in zip(first[2],second[2],strict=True))


def study():
    commit,old,packed = archive()
    cases = {(json.dumps(x["identity"]),x["row"],x["route"],x["rank"],x["format"]): x for x in old}
    saved = native_records()
    rows = []
    oracle = []
    for case in wan(outputs=2*PANEL,raw_frames=True):
        shift = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights,-shift)
        tail = weights[PANEL:]
        basis = singular_basis(tail)
        eigen = np.maximum(0.,np.linalg.eigvalsh(tail@tail.T)[::-1])
        identity = json.dumps(case.identity)
        for rank in (16,96):
            directions = basis[:,:rank]
            response = tail@directions
            prepared = prepare_integer_probes(directions)
            profiles = {(b,"uniform"):(b,)*rank for b in RESOLUTIONS}
            for b in RESOLUTIONS:
                profiles[b,"spectral"] = spectral_bits(eigen[:rank],rank*b)
                profiles[b,"reverse"] = spectral_bits(eigen[:rank][::-1],rank*b)
            requirements = defaultdict(list)
            for index,frames in enumerate(case.raw_frames):
                for fmt in ("int8","e4m3"):
                    key = (identity,index,case.route,rank,fmt)
                    first,wide,target,variants = alternatives(cases[key],saved[key],packed,frames,
                            case.frame_exponents[index],weights,response,directions,prepared)
                    selected, = [v for fraction,_,v,_,_ in variants
                                 if fraction==saved[key]["integer_selected_fraction"]]
                    # Use the original residual for the ideal-bit baseline,
                    # independent of the snapped fraction and coded probe error.
                    raw = terms_at(case.route,frames)
                    scale = max(1.,float(max(map(abs,raw))))
                    raw_codes,source_lattice,*_ = original_cells(raw,fmt)
                    actual_residual = (np.asarray(raw_codes,dtype=float)/(scale*(1<<source_lattice))
                                       -np.asarray(raw,dtype=float)/scale)
                    ideal_projection = directions.T@actual_residual
                    exact_source_error = max(0.,first[0]-float(ideal_projection@ideal_projection))
                    base_refine = refinement_profile(first,float(ideal_projection@ideal_projection),
                                                     eigen,prepared[2],rank)
                    ideal_bound = base_refine["ideal"]
                    changed_refine = [dict(fraction=t,**refinement_profile(candidate,norm**2,eigen,prepared[2],rank))
                                      for t,_,candidate,_,norm in variants]
                    assert abs(ideal_bound-point_limit(first[1],eigen[rank]*exact_source_error)**.5)<2e-10
                    budget_rows = []
                    for (bits,how),shape in profiles.items():
                        assert sum(shape)==rank*bits
                        base,original,ceiling = evaluate(first,wide,shape,bits,target,response,eigen,prepared[2])
                        fixed_matches,decode_matches,changed_matches = set(),set(),0
                        for fraction,edits,candidate,value,_ in variants:
                            msg,observed,upper = evaluate(candidate,value,shape,bits,target,response,eigen,prepared[2])
                            assert ceiling >= original-1e-10 and upper>=observed-1e-10
                            matches = msg==base
                            changed_matches += matches and edits>0
                            if how=="uniform":
                                known, = [a["integer_metadata"][str(bits)] for a in saved[key]["results"]
                                          if a["fraction"]==fraction]
                                assert matches==known["same"]
                                np.testing.assert_allclose((observed,upper),(known["candidate"],known["upper"]),
                                                           rtol=2e-8,atol=2e-10)
                            if matches:
                                for d in DIVISORS:
                                    if opposite(first[3],candidate[3],d):
                                        fixed_matches.add(d)
                                    if opposite(original,observed,d):
                                        decode_matches.add(d)
                        budget_rows.append(dict(bits=bits,profile=how,wire_bits=payload_bits(shape,bits),
                                                allocated=shape,fixed=sorted(fixed_matches),
                                                decoded=sorted(decode_matches),changed_matches=changed_matches,
                                                fixed_original=first[3],decoded_original=original,upper=ceiling))
                    for b,d in product(RESOLUTIONS,DIVISORS):
                        requirement = oracle_requirements(first,selected,b,d)
                        if requirement is not None:
                            requirements[b,d].append(requirement)
                    rows.append(dict(identity=case.identity, row=index,route=case.route,format=fmt,
                                     rank=rank,ideal_source_sphere_bound=ideal_bound,outcome=budget_rows,
                                     refinement=base_refine,changed_refinement=changed_refine))
            for b,d in product(RESOLUTIONS,DIVISORS):
                req = requirements[b,d]
                optimum = separate_pairs(req,rank)
                if optimum is not None:
                    assert all(any(a>=v for a,v in zip(optimum[1],q,strict=True)) for q in req)
                oracle.append(dict(identity=case.identity,route=case.route,rank=rank,bits=b,divisor=d,
                                   pair_count=len(req),minimum=optimum,requirements=req))
    assert len(rows)==48
    return rows,oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    checks=controls()
    rows,oracle=study()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(dict(records=rows,oracle=oracle,controls=checks),allow_nan=False).encode(),mtime=0))
    print(f"Checked {len(rows)} matched workloads and {checks} exact allocation controls.",flush=True)


if __name__ == "__main__":
    main()
