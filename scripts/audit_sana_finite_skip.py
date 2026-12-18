"""Verify finite residual format choices before signed skip delivery."""

import argparse
from bisect import bisect_left
import gzip
from itertools import product
import json
from pathlib import Path

from audit_sana_gated_carrier import CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, encoded_error, native_rows
from gated_skip_sidecar import outward
from shared_skip_rounding import band_increment, controls, norm_constrained_charge, norm_floor, peak_increment, rounded


BITS = 8
MINIMUM = 2*GRID_BITS+EXTRA-133
DIVISORS = (128,256,512)
META_BYTES = {'peak':6, 'band_local':38, 'band_exact':38, 'oracle':6,
              'group_peak':12, 'range_peak':6, 'range_group':12, 'energy_peak':6}
REPAIRS = ('peak','range_peak','group_peak','oracle')


def range_charge(original, wide, gate, radius, peak):
    """Bound the finite increment without reconstructing a candidate code."""
    room = radius*abs(gate)
    low,high = (rounded(original+d,BITS,MINIMUM) for d in (-room,room))
    return max(peak_increment(wide,low,peak,BITS,MINIMUM),
               peak_increment(wide,high,peak,BITS,MINIMUM))


def escape_costs(charges, actual, payload):
    """Uniform three-byte exceptions, retaining the chosen panel scale."""
    ordered = sorted(((value,-i) for i,value in enumerate(charges) if value),reverse=True)
    remainder = sum(charges)
    realized = sum(actual)
    result = []
    for k,(charge,index) in enumerate(ordered,1):
        size = payload+1+3*k
        if size>=256:
            break
        remainder -= charge
        realized -= actual[-index]
        assert 0<=realized<=remainder
        result.append((size,remainder,realized,k))
    return result


def prepare_panel(value, gate, skip):
    wide_inputs = tuple((g*x)<<EXTRA for g,x in zip(gate,value,strict=True))
    wide_product = tuple(rounded(x,BITS,MINIMUM) for x in wide_inputs)
    skip_input = tuple(s << (GRID_BITS+EXTRA) for s in skip)
    peak = max(map(abs,skip_input))
    group_peak = [max(map(abs,skip_input[j:j+32])) for j in range(0,len(skip_input),32)]
    top = max(3,peak.bit_length()-1)
    bands = tuple(min(3,top-(abs(s).bit_length()-1)) for s in skip_input)
    assert all(0<=code<=3 for code in bands)
    ref = tuple(rounded(s+a,BITS,MINIMUM) for s,a in zip(skip_input,wide_product,strict=True))
    exact_signal = sum(x*x for x in ref)
    skip_energy = outward(sum(x*x for x in skip_input))
    lower_signal = norm_floor(skip_energy,wide_product,BITS,MINIMUM)
    assert 0<=lower_signal<=exact_signal
    options = [('bf16',256,dict.fromkeys(META_BYTES,0),0)]
    counts = []
    repairs = {mode:[] for mode in REPAIRS}
    for name,payload,codebook in CODEBOOKS:
        common,delta,max_gap = encoded_error(value,codebook)
        radius = max_gap << (EXTRA-common-1)
        low_product = tuple(rounded(u+((g*d)<<(EXTRA-common)),BITS,MINIMUM)
                            for u,g,d in zip(wide_inputs,gate,delta,strict=True))
        contributions = {mode:[] for mode in META_BYTES}
        equal,bands_usable = 0,0
        for i,(a,b,s,band,w,g,u) in enumerate(zip(wide_product,low_product,skip_input,bands,ref,gate,wide_inputs,
                                                strict=True)):
            grouped = group_peak[i//32]
            rp = range_charge(u,a,g,radius,peak)
            rg = range_charge(u,a,g,radius,grouped)
            contributions['range_peak'].append(rp*rp)
            contributions['range_group'].append(rg*rg)
            if a==b:
                equal += 1
                for key in ('peak','band_local','band_exact','oracle','group_peak'):
                    contributions[key].append(0)
                continue
            actual = abs(rounded(s+b,BITS,MINIMUM)-w)
            loose = peak_increment(a,b,peak,BITS,MINIMUM)
            local = band_increment(a,b,peak,top-band,band==3,BITS,MINIMUM,False)
            tight = band_increment(a,b,peak,top-band,band==3,BITS,MINIMUM,True)
            gp = peak_increment(a,b,grouped,BITS,MINIMUM)
            assert actual<=tight<=local<=loose<=rp and actual<=gp<=min(loose,rg)
            bands_usable += band!=3
            for key,err in (('peak',loose),('band_local',local),('band_exact',tight),('oracle',actual),('group_peak',gp)):
                contributions[key].append(err*err)
        bounds = {key:sum(terms) for key,terms in contributions.items()}
        coupled = norm_constrained_charge(tuple(zip(wide_product,low_product,strict=True)),skip_energy[1],
                                          peak,BITS,MINIMUM)
        assert bounds['oracle']<=coupled<=bounds['peak']
        bounds['energy_peak'] = coupled
        for mode in REPAIRS:
            repairs[mode].append([(name,size,charge,actual,lanes) for size,charge,actual,lanes in
                                  escape_costs(contributions[mode],contributions['oracle'],payload)])
        counts.append((name,equal,bands_usable,bounds))
        options.append((name,payload,bounds,bounds['oracle']))
    return dict(signal=exact_signal,lower=lower_signal,choices=options,evaluated=counts,repairs=repairs)


def choose(panels, divisor, lag, mode, repair=False, baseline=None):
    credit = 0
    signal = 0
    exact_spent = 0
    selected = []
    for j,panel in enumerate(panels):
        # Before the current decision we know the candidate product and an
        # upstream summary. Full skip arrives through the exact-credit queue.
        credit += panel['lower']
        if j>=lag:
            older = panels[j-lag]
            credit += older['signal']-older['lower']
        limit = credit//(divisor**2)
        if baseline is not None:
            limit = min(limit,baseline[j][3])
        options = [(name,size,bounds[mode],exact,0) for name,size,bounds,exact in panel['choices']]
        if repair:
            for frontier in panel['repairs'][mode]:
                index = bisect_left(frontier,-limit,key=lambda entry:-entry[2])
                if index<len(frontier):
                    options.append(frontier[index])
        name,size,bound,exact,lanes = min((item for item in options if item[2]<=limit),
                                        key=lambda item:(item[1],item[2],item[0],item[-1]))
        credit -= divisor**2*bound
        exact_spent += exact
        signal += panel['signal']
        assert credit>=0 and divisor**2*exact_spent<=signal
        if baseline is not None:
            assert size<=baseline[j][0] and bound<=baseline[j][3]
        selected.append((size,name,lanes,bound))
    return selected


def evaluate(gate, value, skip):
    panels = []
    for i in range(0,CHANNELS,PANEL):
        band = slice(i,i+PANEL)
        panels.append(prepare_panel(value[band],gate[band],skip[band]))
    decisions = []
    baselines = {}
    for divisor,lag,mode in product(DIVISORS,(0,3,9),META_BYTES):
        outcome = choose(panels,divisor,lag,mode)
        baselines[divisor,lag,mode] = outcome
        decisions.append(dict(divisor=divisor,lag=lag,mode=mode,metadata=9*META_BYTES[mode],
                              payload=[x[0] for x in outcome],formats=[x[1] for x in outcome]))
    repaired,guarded = [],[]
    for divisor,lag,mode in product(DIVISORS,(0,3,9),REPAIRS):
        for records,baseline in ((repaired,None),(guarded,baselines[divisor,lag,mode])):
            outcome = choose(panels,divisor,lag,mode,True,baseline)
            records.append(dict(divisor=divisor,lag=lag,mode=mode,metadata=9*META_BYTES[mode],
                                payload=[x[0] for x in outcome],formats=[x[1] for x in outcome],
                                escapes=[x[2] for x in outcome]))
    totals = []
    for offset in range(len(CODEBOOKS)):
        rows = [p['evaluated'][offset] for p in panels]
        assert len({r[0] for r in rows})==1
        totals.append(dict(format=rows[0][0],equal=sum(r[1] for r in rows),
                           comparable=sum(r[2] for r in rows),error={k:sum(r[3][k] for r in rows) for k in META_BYTES}))
    return dict(decisions=decisions,repairs=repaired,guarded_repairs=guarded,totals=totals,
                early=[p['lower'] for p in panels],exact=[p['signal'] for p in panels])


def repair_controls():
    from itertools import combinations

    checked = 0
    for charges in product(range(4),repeat=6):
        ordered = escape_costs(charges,charges,130)
        for _,value,realized,k in ordered:
            exhaustive = min(sum(charges)-sum(item) for item in combinations(charges,k))
            assert exhaustive==value==realized
            checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg = parser.parse_args()
    checks = controls()
    results = [dict(call=i,row=j,**evaluate(g,v,s)) for (i,j),g,v,s in native_rows()]
    assert len(results)==896
    arg.output.parent.mkdir(parents=True,exist_ok=True)
    arg.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks,repair_controls=repair_controls(),records=results),
                                                   allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
