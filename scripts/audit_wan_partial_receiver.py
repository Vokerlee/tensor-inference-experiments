"""Replay signed channel observations before a narrow temporal tail commits."""

import argparse
import gzip
import json
from pathlib import Path

from audit_wan_joint_temporal_cells import captured_cases, receive, relative
from audit_wan_uniform_gate import BUDGETS, add_fragments, known_witness, scaled_anchor
from audit_wan_joint_gram import raw_from_patch
from contrast_operand_lowering import INPUT, transform
from joint_temporal_cells import WIDTH, encode, spans
from wan_partial_receiver import (certificate, coarse_hidden, controls, energy, exact_hidden, gram_verdict,
                                 normalized_gram, observed_pair, orthogonal_state, quadratic, reflect_hidden)
from wan_tail_energy import ceil_sqrt, finite_radius
from wan_uniform_cell import ceil
from wan_uniform_service import LINK_BYTES, PACKETS, code_packets, finish, fragments, issue_ready, latest, source_pair


RANKS = (0, 4, 8, 16, 32, 48, 64, 96, 128)
RATES = (128, 512, 2048, 8192)


def compile_masks(weights, start):
    """Use a prepared weight-only order and Gershgorin bounds for each hidden block."""
    count = len(weights[0])
    rows = [[[x for stream in col for x in stream[start:]] for col in branch] for branch in weights]
    order = sorted(range(count), key=lambda i: (-sum(energy(b[i]) for b in rows),i))
    grams = []
    for branch in rows:
        gram = [[0]*count for _ in branch]
        for i,row in enumerate(branch):
            for j in range(i,count):
                term = abs(sum(x*y for x,y in zip(row,branch[j],strict=True)))
                gram[i][j] = gram[j][i] = term
        grams.append(gram)
    result = []
    for rank in RANKS:
        mask = set(order[:rank])
        rest = order[rank:]
        maxima = [max((sum(g[i][j] for j in rest) for i in rest),default=0) for g in grams]
        result.append((rank,mask,maxima))
    return result


def hidden_limits(mask, weight_bounds, low, residual, wide_round, low_round):
    approximation, difference = [], []
    for low_energy,diff_energy,cap,wr,lr in zip(low,residual,weight_bounds,wide_round,low_round,strict=True):
        approximation.append(ceil_sqrt(cap*low_energy)+ceil_sqrt(energy(x for i,x in enumerate(lr) if i not in mask)))
        difference.append(ceil_sqrt(cap*diff_energy)+ceil_sqrt(energy(a+b for i,(a,b) in enumerate(zip(wr,lr,strict=True)) if i not in mask)))
    return approximation,difference


def schedule(prefix, route, rank):
    """Price a separate dot engine and a batched exact FP32-column descriptor."""
    result = {}
    for layout in ('frame','packet'):
        initial, *_ = fragments(layout,0,prefix)
        wide, direct, winograd = fragments(layout,prefix,PACKETS)
        code_ready = code_packets(layout)[route]
        jobs = []
        for frames in ((0,1,2),(1,2,3)):
            for frame in frames:
                for packet in range(prefix,PACKETS):
                    jobs.extend((t,rank*(WIDTH//2)) for t in source_pair(frame,packet,layout))
                    jobs.append((code_ready[frame][packet],rank*WIDTH))
        begin = finish(initial,0)-4
        deadline = finish(issue_ready(layout)[0],0)
        final_gate = latest(wide,deadline)
        continuation = (direct,winograd)[route]
        costs = {}
        for rate in RATES:
            elapsed = 0
            for ready, work in sorted(jobs):
                elapsed = max(elapsed,ready*rate)+work
            # Column accumulators cannot be closed until the common wide prefix exists.
            done = max(begin,ceil(elapsed,rate))
            gate = done+ceil(16*rank,LINK_BYTES)
            costs[rate] = dict(gate=gate,wide=finish(wide,gate),low=finish(continuation,gate),
                               safe=gate<=final_gate,earlier=finish(continuation,gate)<deadline)
        result[layout] = dict(prefix=begin,deadline=deadline,latest_gate=final_gate,variants=costs,
                              descriptor_bytes=16*rank,review_products=sum(work for _,work in jobs),
                              wide_products=len(wide)*128*128)
    return result


def evaluate(raw, weights, scale, compiled):
    peak = max(1,max(abs(x) for row in raw for x in row))
    denominator = peak << scale
    exponent = -(peak.bit_length()+scale)
    plane = transform(INPUT,raw)
    records = []
    packed = tuple(encode(rows,spans(len(raw[0]))) for rows in (raw,plane))
    for prefix in (7,8):
        start = prefix*WIDTH
        end = len(raw[0])
        anchor = add_fragments(weights['direct'],raw,WIDTH//2,exponent,0,start)
        wide = add_fragments(weights['direct'],raw,WIDTH//2,exponent,start,end,anchor)
        target = receive(wide,denominator)
        for idx,(route,terms,encoded) in enumerate(zip(weights,(raw,plane),packed,strict=True)):
            common = max(x[1] for x in encoded)
            q = tuple(tuple(a << (common-c) for a in row) for row,c,_ in encoded)
            prefix_scaled = scaled_anchor(anchor,common)[:2]
            exact_wide = [[x << common for x in row] for row in wide]
            low = add_fragments(weights[route],q,WIDTH,exponent-common,start,end,prefix_scaled)
            narrowed = receive(low,denominator << common)
            actual = {k:relative(narrowed,target,k) for k in BUDGETS}
            gram = normalized_gram((*exact_wide,*low),denominator<<common)
            assert actual == {k:gram_verdict(gram,k) for k in BUDGETS}
            wide_source = tuple(tuple(x << common for x in row) for row in raw)
            source = tuple(tuple(x << common for x in row) for row in terms)
            wide_round = finite_radius(weights['direct'],wide_source,prefix_scaled,128,exponent-common,start)
            low_round = finite_radius(weights[route],q,prefix_scaled,256,exponent-common,start)
            low_energy,residual = [],[]
            for frames in ((0,1,2),(1,2,3)):
                low_energy.append(sum(energy(q[j][start:]) for j in frames))
                residual.append(sum(energy(a-b for a,b in zip(source[j][start:],q[j][start:],strict=True)) for j in frames))
            attempts = []
            for rank,mask,weight_bounds in compiled[prefix,route]:
                wide_observed = observed_pair(exact_wide,mask)
                low_observed = observed_pair(low,mask)
                oracle = exact_hidden(exact_wide,low,mask)
                bound = coarse_hidden(prefix_scaled,*hidden_limits(mask,weight_bounds,low_energy,residual,wide_round,low_round),mask)
                for ((ow,ow_upper),(ol,ol_upper),od),((bw,bw_upper),(bl,bl_upper),bd) in zip(oracle,bound,strict=True):
                    assert bw<=ow==ow_upper<=bw_upper and bl<=ol==ol_upper<=bl_upper and od<=bd
                entry = dict(rank=rank)
                for name,hidden in (('causal',bound),('oracle',oracle)):
                    u,l = certificate(wide_observed,low_observed,hidden,denominator<<common,len(wide[0]))
                    cert = {k:l>0 and k*k*u<=l for k in BUDGETS}
                    assert all(not yes or relative(narrowed,target,k) is True for k,yes in cert.items())
                    entry[name] = dict(upper=u,lower=l,admitted=cert)
                reflected = reflect_hidden(exact_wide,low,mask)
                rw,rl = reflected[:2],reflected[2:]
                assert observed_pair(rw,mask)==wide_observed and observed_pair(rl,mask)==low_observed
                assert exact_hidden(rw,rl,mask)==oracle
                other = normalized_gram(reflected,denominator<<common)
                reference, candidate = [receive(v,denominator<<common) for v in (rw,rl)]
                verdicts = {k:gram_verdict(other,k) for k in BUDGETS}
                assert verdicts == {k:relative(candidate,reference,k) for k in BUDGETS}
                entry['reflected'] = verdicts
                visible = normalized_gram((*exact_wide,*low),denominator<<common,mask)
                hidden = normalized_gram((*exact_wide,*low),denominator<<common,set(range(len(wide[0])))-mask)
                extrema = {k:orthogonal_state(visible,hidden,k) for k in BUDGETS}
                for k, limits in extrema.items():
                    if limits['minimum'][0]>0:
                        assert actual[k] is not True and verdicts[k] is not True
                    if limits['maximum'][1]<=0:
                        assert actual[k] is not False and verdicts[k] is not False
                entry['orthogonal'] = extrema
                entry['signal_visible'] = quadratic(visible,(-1,1,0,0))[0]
                attempts.append(entry)
            records.append(dict(prefix=prefix,route=route,actual=actual,attempts=attempts))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    arg = parser.parse_args()
    checks = controls()
    expansion, seed, changed, witness = known_witness()
    records = []
    last = None
    for meta,raw,weights,scale in captured_cases():
        assert tuple(weights)==('direct','winograd')
        if weights is not last:
            compiled = {(p,r):compile_masks(w,p*WIDTH) for p in (7,8) for r,w in weights.items()}
            last = weights
        records.append(dict(**meta,kind='captured',paths=evaluate(raw,weights,scale,compiled)))
        if (meta['call'],meta['pair'])==(63,1):
            before = raw_from_patch(tuple(tuple(a<<expansion for a in row) for row in raw),seed)
            after = raw_from_patch(before,changed)
            records.extend(dict(**meta,kind=kind,paths=evaluate(x,weights,scale,compiled))
                           for kind,x in (('energy-before',before),('energy-after',after)))
    assert len(records)==14
    schedules = [dict(prefix=p,route=r,rank=k,profiles=schedule(p,i,k)) for p in (7,8)
                 for i,r in enumerate(('direct','winograd')) for k in RANKS]
    arg.output.parent.mkdir(parents=True,exist_ok=True)
    arg.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks,witness=witness,records=records,schedules=schedules),
                                                   allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
