"""Replay BF16 cells and compact decision messages at a protected Wan output."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from math import frexp
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from conv_lattice_promotion import raw_integer
from learned_rank_geometry_inputs import wan
from ltx_norm2_lowering_comparison import compare
from measured_residual_correction import singular_basis
from protected_cell_raw_frames import reconstruct
from protected_native_cell import (BITS, STEPS, compatible_native, controls, integer_projections,
                                   observer_message, original_cells, prepare_integer_probes,
                                   spectral_box_upper, terms_at)
from protected_normalization_radius import point_limit


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT/"reports/statistics/2026-12-17-protected-cell-geometry"
DIVISORS = (8,16,32,64)
PANEL = 128


def archive():
    index = json.loads((PREVIOUS/"index.json").read_bytes())
    raw = (PREVIOUS/"evidence.zip").read_bytes()
    item, = [a for a in index["files"] if a["archive"]=="evidence.zip"]
    assert item["sha256"] == sha256(raw).hexdigest() and item["bytes"]==len(raw)
    with ZipFile(BytesIO(raw)) as z:
        records = json.loads(gzip.decompress(z.read("report.json.gz")))["records"]
        payload = z.read("residual-witnesses.bin")
    return index["source_commit"],records,payload


def decode_witness(codes, frames, route, packed, record, unit):
    handle = record["raw_frames"] if route=="winograd" else record
    assert handle is not None
    offset = handle["witness_offset"]
    value = packed[offset:offset+8*record["terms"]]
    assert len(value) == 8*record["terms"] and sha256(value).hexdigest()==handle["witness_sha256"]
    source = (codes-np.frombuffer(value,dtype="<f8"))*unit
    if route=="winograd":
        return reconstruct(source.reshape(3,-1),np.asarray(frames[1],dtype=float))
    return source.reshape(4,-1)


def bf16_word(value, unit):
    if not value:
        return 0
    sign = 32768 if value<0 else 0
    magnitude = abs(value)
    top = magnitude.bit_length()-1+unit
    if top < -126:
        result = sign|(magnitude<<(unit+133))
    else:
        cut = magnitude.bit_length()-8
        mantissa = magnitude>>cut if cut>=0 else magnitude<<-cut
        result = sign|((top+127)<<7)|(mantissa-128)
    assert raw_integer(result)==value<<(unit+133)
    return result


def rms(reference, output):
    return (compare(reference,output)[1]/len(reference))**.5


def flips(before, after):
    return [d for d in DIVISORS if before*d<=1<after*d]


def check_messages(original, reference, e, observed_projection, target, response, eigen, probe_error):
    output = {}
    decision_bits = 0
    for bits in BITS:
        original_message,base_projection,base_value = original[bits]
        message,observed = observer_message(reference[:PANEL],e,observed_projection,bits)
        same = original_message==message
        candidate = np.concatenate((reference[:PANEL],target-response@observed))
        value = rms(reference,candidate)
        passed_flips = flips(base_value,value)
        if same and passed_flips:
            decision_bits = bits
            assert np.array_equal(base_projection,observed)
        bound,floor = spectral_box_upper(message,observed,eigen,bits,probe_error)
        base_bound,base_floor = spectral_box_upper(original_message,base_projection,eigen,bits,probe_error)
        actual_error = candidate[PANEL:]-reference[PANEL:]
        assert float(actual_error@actual_error) <= bound + 2e-10
        certified = point_limit(floor,bound)**.5
        assert value <= certified+2e-10
        output[str(bits)] = dict(same=same,flips=passed_flips if same else [],
                                 baseline=base_value,candidate=value,upper=certified,
                                 base_upper=point_limit(base_floor,base_bound)**.5)
    return decision_bits,output


def messages(wide,residual,observed_projection,target,response):
    original = {}
    for bits in BITS:
        message,project = observer_message(wide[:PANEL],residual,observed_projection,bits)
        original[bits] = message,project,rms(wide,np.concatenate((wide[:PANEL],target-response@project)))
    return original


def measure(record, packed, frames, native_unit, weights, basis, response, eigen, prepared_probes):

    route,fmt = record["route"],record["format"]
    raw = terms_at(route,frames)
    unit = max(1.,float(max(map(abs,raw))))
    cell = original_cells(raw,fmt)
    numerators,lattice,_,_,_ = cell
    codes = np.asarray(numerators,dtype=float)/(unit*(1<<lattice))
    source = np.asarray(raw,dtype=float)/unit
    residual = codes-source
    projected = basis.T@residual
    wide = weights@source
    target = weights[PANEL:]@codes
    base_exact = rms(wide,np.concatenate((wide[:PANEL],target-response@projected)))
    encoded_base = integer_projections(prepared_probes,numerators,raw,lattice,unit)
    exact_bases = messages(wide,residual,projected,target,response)
    integer_bases = messages(wide,residual,encoded_base,target,response)
    aim = decode_witness(codes,frames,route,packed,record,unit)
    evaluations = []
    chosen = chosen_integer = None
    chosen_score = integer_score = (-1,-1.)
    for fraction in STEPS:
        fresh,terms,edits,reverted = compatible_native(frames,raw,aim,fraction,route,fmt,native_unit,cell)
        y = np.asarray(terms,dtype=float)/unit
        e = codes-y
        z = basis.T@e
        reference = weights@y
        exact = rms(reference,np.concatenate((reference[:PANEL],target-response@z)))
        equal_lanes = int(np.count_nonzero(reference[:PANEL].astype("<f4").view("<u4")
                                          ==wide[:PANEL].astype("<f4").view("<u4")))
        same_ideal = dict(wide=bool(np.array_equal(reference[:PANEL],wide[:PANEL])),
                          projection=bool(np.array_equal(z,projected)),energy=bool(e@e==residual@residual))
        decision_bits,controls_here = check_messages(exact_bases,reference,e,z,target,response,eigen,None)
        measured = integer_projections(prepared_probes,numerators,terms,lattice,unit)
        quantized_bits,quantized_here = check_messages(integer_bases,reference,e,measured,target,response,eigen,
                                                       prepared_probes[2])
        score = (decision_bits,exact)
        if score>chosen_score:
            chosen_score = score
            chosen = fresh
            chosen_fraction = fraction
        score_int = (quantized_bits,exact)
        if score_int>integer_score:
            integer_score = score_int
            chosen_integer = fresh
            integer_fraction = fraction
        evaluations.append(dict(fraction=fraction, edits=edits,reverted=reverted,
                                equal_wide_fp32_lanes=equal_lanes,same_ideal=same_ideal,exact_rms=exact,
                                exact_flips=flips(base_exact,exact),metadata=controls_here,
                                integer_metadata=quantized_here))
    assert chosen is not None and chosen_integer is not None
    words = np.asarray([bf16_word(i,native_unit) for frame in chosen for i in frame],dtype="<u2").tobytes()
    integer_words = np.asarray([bf16_word(i,native_unit) for frame in chosen_integer
                                for i in frame],dtype="<u2").tobytes()
    return dict(base_exact=base_exact,results=evaluations,
                selected_bits=chosen_score[0],selected_rms=chosen_score[1],word_sha256=sha256(words).hexdigest(),
                selected_fraction=chosen_fraction,integer_selected_fraction=integer_fraction,
                integer_selected_bits=integer_score[0],integer_selected_rms=integer_score[1],
                integer_word_sha256=sha256(integer_words).hexdigest(),
                integer_probe_error=float(np.max(prepared_probes[2])),
                frame_terms=len(frames[0]),unit=native_unit),words,integer_words


def study():
    commit,old,witnesses = archive()
    cases = {(json.dumps(x["identity"]),x["row"],x["route"],x["rank"],x["format"]): x for x in old}
    records = []
    log = bytearray()
    for case in wan(outputs=2*PANEL,raw_frames=True):
        exponent = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights,-exponent)
        full_basis = singular_basis(weights[PANEL:])
        eigen = np.maximum(0.,np.linalg.eigvalsh(weights[PANEL:]@weights[PANEL:].T)[::-1])
        identity = json.dumps(case.identity)
        for rank in (16,96):
            directions = full_basis[:,:rank]
            prepared = prepare_integer_probes(directions)
            for row,frames in enumerate(case.raw_frames):
                for fmt in ("int8","e4m3"):
                    prior = cases[identity,row,case.route,rank,fmt]
                    data,words,integer_words = measure(prior,witnesses,frames,case.frame_exponents[row],
                                         weights,directions,weights[PANEL:]@directions,eigen,prepared)
                    np.testing.assert_allclose(data["base_exact"],prior["base"],rtol=3e-8,atol=1e-11)
                    records.append(dict(identity=case.identity, row=row,route=case.route,rank=rank,format=fmt,
                                        offset=len(log),integer_offset=len(log)+len(words),**data))
                    log.extend(words)
                    log.extend(integer_words)
    assert len(records)==48
    return commit,records,log


def print_counts(records):
    for route in ("im2col","winograd"):
        controls_for_route = [x for x in records if x["route"]==route]
        wide = Counter(t["equal_wide_fp32_lanes"] for x in controls_for_route for t in x["results"])
        print(route,"max_equal_wide_fp32_lanes",max(wide))
        for bits in BITS:
            key = str(bits)
            same = sum(any(z["metadata"][key]["same"] and z["edits"] for z in x["results"])
                       for x in controls_for_route)
            crossed = [sum(any(d in z["metadata"][key]["flips"] for z in x["results"])
                           for x in controls_for_route) for d in DIVISORS]
            print(route,bits,"same",same,"crossings",crossed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT/"results")
    checks = controls()
    commit,results,words = study()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(dict(records=results,controls=checks,prior_source=commit),
                                 allow_nan=False).encode(),mtime=0))
    (args.output/"native-words.bin").write_bytes(words)
    print_counts(results)
    print(f"Checked {len(results)} matched BF16 source alternatives and {checks} finite controls.",flush=True)


if __name__ == "__main__":
    main()
