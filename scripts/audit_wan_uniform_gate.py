"""Compare a uniform Wan admission enclosure with an explicit wide fallback schedule."""

import argparse
from bisect import bisect_left
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_wan_joint_gram import raw_from_patch
from audit_wan_joint_temporal_cells import captured_cases, receive, relative
from audit_wan_joint_temporal_moments import modeled_candidates
from contrast_operand_lowering import INPUT, transform
from joint_temporal_cells import WIDTH, encode, spans
from wan_uniform_cell import (compact_sum, controls as numeric_controls, enclosing_cells, group_bounds, joint_boxes,
                              paired_receive, received_box, rounding_budget, verdict)
from wan_uniform_service import controls as calendar_controls, finish, issue_ready, snapshots


GRAIN = 32
BUDGETS = (2, 4, 8, 16, 32)
PRIOR = Path('reports/statistics/2026-12-18-wan-joint-gram')


def known_witness():
    index = json.loads((PRIOR / 'index.json').read_text())
    content = (PRIOR / 'evidence.zip').read_bytes()
    record, = [f for f in index['files'] if f['archive']=='evidence.zip']
    assert (len(content),sha256(content).hexdigest()) == (record['bytes'],record['sha256'])
    with ZipFile(PRIOR / 'evidence.zip') as archive:
        prior = json.loads(gzip.decompress(archive.read('report.json.gz')))
    group, = [r for r in prior['records'] if (r['call'],r['pair'])==(63,1)]
    for seed in group['records']:
        for case in seed['outcomes']:
            for endpoint in case['path']:
                if endpoint['moves']==1 and endpoint['menus']['16']!=seed['start']['16']:
                    return group['lattice_expansion'], seed['seed'], endpoint['endpoint'], record['sha256']
    raise ValueError('The frozen near-threshold pair is absent')


def compile_groups(weights, grain, ranked):
    length = len(weights[0][0][0])
    a,b = weights
    difference = [tuple(tuple(y-x for x,y in zip(u,v,strict=True)) for u,v in zip(left,right,strict=True))
                  for left,right in zip(a,b,strict=True)]
    compiled = []
    for branch in (a,b,difference):
        columns = []
        for feature in branch:
            groups = []
            for f, row in enumerate(feature):
                if not any(row):
                    continue
                for start in range(0,length,grain):
                    data = row[start:start+grain]
                    index = (f*length+start)//grain
                    summary = ((data,tuple(sorted(range(len(data)),key=data.__getitem__))) if ranked else
                               (min(data),max(data)))
                    groups.append((index,summary))
            columns.append(groups)
        compiled.append(columns)
    return compiled


def compact_windows(raw, unit):
    peaks = [[max(map(abs,row[i:i+WIDTH])) for i in range(0,len(row),WIDTH)] for row in raw]
    observations = []
    for f,row in enumerate(raw):
        for i in range(0,len(row),GRAIN):
            group = [v*unit for v in row[i:i+GRAIN]]
            exact, quantized, _ = compact_sum(group,peaks[f][i//WIDTH]*unit)
            observations.append((quantized,(exact,exact)))
    return peaks, observations


def grouped(boxes):
    return [row[i:i + GRAIN] for row in boxes for i in range(0, len(row), GRAIN)]


def reference_boxes(compiled, raw, joint, measurements, scenarios, exponent):
    # Each tuple describes releases for a full table of optimistic service points.
    points = []
    for order,data in scenarios.items():
        for mode,events in data['observations'].items():
            slots = [bisect_left(data['ticks'],t) for t,_ in events]
            points.append((order,mode,slots,len(data['ticks'])))
    result = {(order,mode): [[],[],[]] for order,mode,*_ in points}
    baseline = {'raw':[[],[],[]], 'joint':[[],[],[]]}
    rounding = [[],[]]
    for branch, columns in enumerate(compiled):
        for col,weights in enumerate(columns):
            updates = [[[0,0] for _ in range(length+1)] for order,mode,slots,length in points]
            low, high, raw_low, raw_high, radius, raw_radius = 0,0,0,0,0,0
            for i,(w,ordered) in weights:
                raw_pair, = group_bounds(w,ordered,raw[i],())
                free, quantized, exact = group_bounds(w,ordered,joint[i],measurements[i])
                a,b = free
                low += a
                high += b
                radius += max(abs(a),abs(b))
                x,y = raw_pair
                raw_low += x
                raw_high += y
                raw_radius += max(abs(x),abs(y))
                for change, (_,mode,slots,_) in zip(updates,points,strict=True):
                    na,nb = quantized if mode=='int8' else exact
                    target = change[slots[i]]
                    target[0] += na-a
                    target[1] += nb-b
            # Each physical K128 fragment covers four of the proof groups.
            if branch < 2:
                port = rounding_budget(radius,len(weights)//4,exponent)
                loose_port = rounding_budget(raw_radius,len(weights)//4,exponent)
                rounding[branch].append((port,loose_port))
            else:
                a = rounding[0][col]
                b = rounding[1][col]
                port,loose_port = a[0]+b[0],a[1]+b[1]
            baseline['raw'][branch].append((raw_low-loose_port,raw_high+loose_port))
            baseline['joint'][branch].append((low-port,high+port))
            for changes,(order,mode,_,length) in zip(updates,points,strict=True):
                a,b = low-port,high+port
                curve = []
                for x,y in changes[:length]:
                    a += x
                    b += y
                    curve.append((a,b))
                result[order,mode][branch].append(curve)
    return baseline,result


def candidate_box(compiled, packets, exponent, denominator):
    common = max(x[1] for x in packets)
    summaries = []
    for row, shift, _ in packets:
        q = tuple(x << (common-shift) for x in row)
        for i in range(0,len(q),WIDTH):
            chunk = q[i:i+WIDTH]
            summaries.append((sum(chunk),sum(map(abs,chunk))))
    box = []
    rounding = [[],[]]
    for branch,stream in enumerate(compiled):
        columns = []
        for col,groups in enumerate(stream):
            lower,upper,peak = 0,0,0
            for i,(a,b) in groups:
                s,l1 = summaries[i]
                center, radius = (a+b)*s,(b-a)*l1
                lower += center-radius
                upper += center+radius
                peak += abs(center)+radius
            if branch < 2:
                pad = rounding_budget(peak,len(groups),exponent-common-1)
                rounding[branch].append(pad)
            else:
                pad = rounding[0][col]+rounding[1][col]
            columns.append((lower-pad,upper+pad))
        box.append(columns)
    return receiver_enclosures(box,denominator << (common+1))


def encloses(outer, inner):
    return all(a <= u <= v <= b for (a,b),(u,v) in zip(outer,inner,strict=True))


def receiver_enclosures(bounds, denominator):
    plain = received_box(bounds[:2],denominator)
    paired = paired_receive(bounds[:2],bounds[2],denominator,plain)
    return plain,paired


def choices(boxes, candidate_boxes, exact, target):
    box,paired = boxes
    assert encloses(box,target)
    assert all(max(a,u)<=min(b,v) for (a,b),(u,v) in zip(paired,target,strict=True))
    results = {}
    for name,(value,partner) in candidate_boxes.items():
        assert encloses(value,exact[name])
        actual = {k:relative(exact[name],target,k) for k in BUDGETS}
        uniform = {k:verdict(box,value,k) for k in BUDGETS}
        given = {k:verdict(box,exact[name],k) for k in BUDGETS}
        shared = {k:verdict(paired,partner,k) for k in BUDGETS}
        shared_given = {k:verdict(paired,exact[name],k) for k in BUDGETS}
        assert all(g=='unknown' or verdict(paired,exact[name],k)==g for k,g in given.items())
        for verdicts in (uniform,given,shared,shared_given):
            for k,decision in verdicts.items():
                assert decision=='unknown' or actual[k] is None or actual[k]==(decision=='admit')
        results[name] = dict(actual=actual, preissue=uniform, with_candidate=given,
                             paired_preissue=shared,paired_with_candidate=shared_given)
    return results


def uncertainty_widths(boxes):
    return [sum(b-a for a,b in box) for box in boxes]


def evaluate(raw, weights, scale, shift, compiled):
    peak = max(1,max(abs(x) for row in raw for x in row))
    denominator = peak << scale
    exponent = -(peak.bit_length()+scale)
    packets = spans(len(raw[0]))
    original = raw,transform(INPUT,raw)
    encoded = tuple(encode(rows,packets) for rows in original)
    bits = max(c for pack in encoded for _,c,_ in pack)+1
    raw_cells,plane_cells = (enclosing_cells(rows,pack,packets,bits) for rows,pack in zip(original,encoded,strict=True))
    joint = joint_boxes(raw_cells,plane_cells)
    for row,intervals in zip(raw,joint,strict=True):
        assert all(a <= x << bits <= b for x,(a,b) in zip(row,intervals,strict=True))
    peaks, measurements = compact_windows(raw,1 << bits)
    scenarios = {o:snapshots(o,peaks,shift) for o in ('frame','packet')}
    reference, known = modeled_candidates(raw,encoded,weights,denominator,exponent)
    target = receive(reference,denominator)
    candidates = {key:candidate_box(compiled[key],pack,exponent,denominator)
                  for key,pack in zip(('direct','winograd'),encoded,strict=True)}
    baseline, curves = reference_boxes(compiled['wide'],grouped(raw_cells),grouped(joint),
                                       measurements,scenarios,exponent-bits)
    widened_den = denominator << bits
    envelopes = {name:receiver_enclosures(box,widened_den) for name,box in baseline.items()}
    base = {name:choices(box,candidates,known,target) for name,box in envelopes.items()}
    outcomes = {}
    for order, scenario in scenarios.items():
        available = {}
        for mode in ('int8','exact'):
            timed = []
            columns = curves[order,mode]
            for i,tick in enumerate(scenario['ticks']):
                preacts = [[row[i] for row in branch] for branch in columns]
                contour = receiver_enclosures(preacts,widened_den)
                result = choices(contour,candidates,known,target)
                desc = [size for arrival,size in scenario['observations'][mode] if arrival <= tick]
                timed.append(dict(tick=tick, count=len(desc), bytes=sum(desc), routes=result,
                                  widths=uncertainty_widths(contour)))
            available[mode] = timed
        wide,*_ = issue_ready(order)
        outcomes[order] = dict(base=scenario['base'], codes=scenario['codes'], latest=scenario['gates'],
                               candidate_available=scenario['completed_candidate'], prefix=available,
                               wide_after_trial={k:finish(wide,t+1) for k,t in scenario['completed_candidate'].items()})
    raw_bytes = 2*sum(map(len,raw))
    both_code_bytes = sum(len(row) for branch in original for row in branch)
    return dict(base=base, base_widths={k:uncertainty_widths(x) for k,x in envelopes.items()}, clocks=outcomes,
                staged_raw_bytes=raw_bytes, staged_both_code_bytes=both_code_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    controls = numeric_controls()+calendar_controls()
    expansion, seed, changed, digest = known_witness()
    records = []
    last = None
    for meta,raw,weights,scale in captured_cases():
        if weights is not last:
            compiled = {k:compile_groups(v,WIDTH,False) for k,v in weights.items()}
            compiled['wide'] = compile_groups(weights['direct'],GRAIN,True)
            last = weights
        records.append(dict(**meta,kind='captured',**evaluate(raw,weights,scale,meta['shift'],compiled)))
        if (meta['call'],meta['pair'])==(63,1):
            expanded = tuple(tuple(a << expansion for a in row) for row in raw)
            before = raw_from_patch(expanded,seed)
            after = raw_from_patch(before,changed)
            states = [evaluate(x,weights,scale,meta['shift']-expansion,compiled) for x in (before,after)]
            assert states[0]['base']['joint']['winograd']['actual'][16] is False
            assert states[1]['base']['joint']['winograd']['actual'][16] is True
            for state,kind in zip(states,('energy-before','energy-after'),strict=True):
                records.append(dict(**meta,kind=kind,**state))
    assert len(records)==14
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=controls,witness_digest=digest,records=records),
                                                       allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
