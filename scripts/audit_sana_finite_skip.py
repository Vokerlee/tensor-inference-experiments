"""Verify finite residual format choices before signed skip delivery."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

from audit_sana_gated_carrier import CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, encoded_error, native_rows
from gated_skip_sidecar import outward
from shared_skip_rounding import band_increment, controls, norm_floor, peak_increment, rounded


BITS = 8
MINIMUM = 2*GRID_BITS+EXTRA-133
DIVISORS = (128,256,512)
META_BYTES = {'peak':6, 'band_local':38, 'band_exact':38, 'oracle':6,
              'group_peak':12, 'range_peak':6, 'range_group':12}


def range_charge(original, wide, gate, radius, peak):
    """Bound the finite increment without reconstructing a candidate code."""
    room = radius*abs(gate)
    low,high = (rounded(original+d,BITS,MINIMUM) for d in (-room,room))
    return max(peak_increment(wide,low,peak,BITS,MINIMUM),
               peak_increment(wide,high,peak,BITS,MINIMUM))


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
    lower_signal = norm_floor(outward(sum(x*x for x in skip_input)),wide_product,BITS,MINIMUM)
    assert 0<=lower_signal<=exact_signal
    options = [('bf16',256,dict.fromkeys(META_BYTES,0),0)]
    counts = []
    for name,payload,codebook in CODEBOOKS:
        common,delta,max_gap = encoded_error(value,codebook)
        radius = max_gap << (EXTRA-common-1)
        low_product = tuple(rounded(u+((g*d)<<(EXTRA-common)),BITS,MINIMUM)
                            for u,g,d in zip(wide_inputs,gate,delta,strict=True))
        bounds = dict.fromkeys(META_BYTES,0)
        equal,bands_usable = 0,0
        for i,(a,b,s,band,w,g,u) in enumerate(zip(wide_product,low_product,skip_input,bands,ref,gate,wide_inputs,
                                                strict=True)):
            grouped = group_peak[i//32]
            rp = range_charge(u,a,g,radius,peak)
            rg = range_charge(u,a,g,radius,grouped)
            bounds['range_peak'] += rp*rp
            bounds['range_group'] += rg*rg
            if a==b:
                equal += 1
                continue
            actual = abs(rounded(s+b,BITS,MINIMUM)-w)
            loose = peak_increment(a,b,peak,BITS,MINIMUM)
            local = band_increment(a,b,peak,top-band,band==3,BITS,MINIMUM,False)
            tight = band_increment(a,b,peak,top-band,band==3,BITS,MINIMUM,True)
            gp = peak_increment(a,b,grouped,BITS,MINIMUM)
            assert actual<=tight<=local<=loose<=rp and actual<=gp<=min(loose,rg)
            bands_usable += band!=3
            for key,err in (('peak',loose),('band_local',local),('band_exact',tight),('oracle',actual),('group_peak',gp)):
                bounds[key] += err*err
        counts.append((name,equal,bands_usable,bounds))
        options.append((name,payload,bounds,bounds['oracle']))
    return dict(signal=exact_signal,lower=lower_signal,choices=options,evaluated=counts)


def choose(panels, divisor, lag, mode):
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
        name,size,bounds,exact = min(
            (item for item in panel['choices'] if divisor**2*item[2][mode]<=credit),
            key=lambda item:(item[1],item[2][mode],item[0]))
        credit -= divisor**2*bounds[mode]
        exact_spent += exact
        signal += panel['signal']
        assert credit>=0 and divisor**2*exact_spent<=signal
        selected.append((size,name))
    return selected


def evaluate(gate, value, skip):
    panels = []
    for i in range(0,CHANNELS,PANEL):
        band = slice(i,i+PANEL)
        panels.append(prepare_panel(value[band],gate[band],skip[band]))
    decisions = []
    for divisor,lag,mode in product(DIVISORS,(0,3,9),META_BYTES):
        outcome = choose(panels,divisor,lag,mode)
        decisions.append(dict(divisor=divisor,lag=lag,mode=mode,metadata=9*META_BYTES[mode],
                              payload=[x[0] for x in outcome],formats=[x[1] for x in outcome]))
    totals = []
    for offset in range(len(CODEBOOKS)):
        rows = [p['evaluated'][offset] for p in panels]
        assert len({r[0] for r in rows})==1
        totals.append(dict(format=rows[0][0],equal=sum(r[1] for r in rows),
                           comparable=sum(r[2] for r in rows),error={k:sum(r[3][k] for r in rows) for k in META_BYTES}))
    return dict(decisions=decisions,totals=totals,early=[p['lower'] for p in panels],exact=[p['signal'] for p in panels])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg = parser.parse_args()
    checks = controls()
    results = [dict(call=i,row=j,**evaluate(g,v,s)) for (i,j),g,v,s in native_rows()]
    assert len(results)==896
    arg.output.parent.mkdir(parents=True,exist_ok=True)
    arg.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks,records=results),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
