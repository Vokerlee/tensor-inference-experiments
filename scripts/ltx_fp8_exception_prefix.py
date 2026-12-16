"""Maintain a bounded causal list of possible FP8 residue corrections."""

import argparse
from hashlib import sha256
import heapq
from itertools import product
import json
from pathlib import Path

from ltx_residue_observer import covering, delta, raw_vectors, rung, unpack

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-fp8-exception-prefix-20261216/protocol.json'


def first_loss(significand):
    start = max(0, significand.bit_length()-4)
    code = (significand + delta(1,significand,start)) >> start
    assert code > 0
    return start+(code & -code).bit_length()


def queue(tags, capacity):
    entries = []
    omitted = None
    writes = 0
    for threshold,lane in tags:
        item = (-threshold,-lane)
        dropped = None
        if len(entries)<capacity:
            heapq.heappush(entries,item)
            writes += 1
        elif entries and item>entries[0]:
            dropped = -heapq.heapreplace(entries,item)[0]
            writes += 1
        else:
            dropped = threshold
        if dropped is not None:
            omitted = dropped if omitted is None else min(omitted,dropped)
    return [(-threshold,-lane) for threshold,lane in entries],omitted,writes


def panel_data(words,protocol):
    bits = protocol['grid_bits']
    width = protocol['panel']
    rows = []
    for pos in range(0,len(words)-width,width):
        data = [unpack(x,bits) for x in words[pos:pos+width]]
        xs = [sign*(m<<exponent) for sign,m,exponent in data]
        maximum = max(map(abs,xs))
        header, integer = covering(maximum,448), covering(maximum,7)
        raw4, full, nominal = [], [], []
        floors, exact = [], []
        for lane,(sign,m,e) in enumerate(data):
            d4,d8 = rung(sign,m,e,integer,False),rung(sign,m,e,header,True)
            h0 = max(0,m.bit_length()-4)
            d0 = delta(sign,m,h0)
            raw4.append((d4*d4)<<(2*e))
            full.append((d8*d8)<<(2*e))
            nominal.append((d0*d0)<<(2*e))
            if m:
                floors.append((e+h0+10,lane))
                exact.append((e+first_loss(m)+9,lane))
        options = {}
        for name,tags in (('floor',floors),('first_loss',exact)):
            active = sum(t<=header for t,_ in tags)
            for k in protocol['capacities']:
                kept,omitted,writes = queue(tags,k)
                failed = omitted is not None and omitted<=header
                assert failed==(active>k)
                if not failed:
                    restore = nominal.copy()
                    for threshold,lane in kept:
                        if threshold<=header:
                            restore[lane] = full[lane]
                    assert restore==full
                options[name,k] = (active,writes,failed)
        rows.append((xs,raw4,full,options))
    return rows


def select(panels,fixture,protocol):
    width = protocol['panel']
    eps = protocol['epsilon_denominator']
    energy = protocol['channels'] << (protocol['grid_bits']*2)
    panels_paid = []
    for index,(xs,loss4,loss8,options) in enumerate(panels):
        energy += sum(x*x for x in xs)*eps
        gains = [fixture[(index*width+i)%len(fixture)] for i in range(width)]
        weights = [(g*(14 if g*x<=0 and b<=0 else 32))**2 for x,(g,b) in zip(xs,gains,strict=True)]
        charge = [sum(w*e for w,e in zip(weights,loss,strict=True)) for loss in (loss4,loss8)]
        panels_paid.append((energy,charge,options))
    outputs = []
    for target,tag,cap,policy in product(protocol['tolerance_denominators'],protocol['tag_modes'],
                                         protocol['capacities'],protocol['policies']):
        record = []
        spent = 0
        for energy,losses,options in panels_paid:
            blocked = options[tag,cap][-1] and policy=='skip_fp8'
            candidates = [(0,losses[0]),(2,0)] if blocked else [(0,losses[0]),(1,losses[1]),(2,0)]
            selected,charge = next((mode,cost) for mode,cost in candidates if (spent+cost)*eps*target**2<=energy*784)
            record.append(selected)
            spent += charge
        outputs.append(record)
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    frozen=PROTOCOL.read_bytes(); protocol=json.loads(frozen)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'cases.jsonl').open('w',encoding='utf-8') as report:
        for label,words in raw_vectors(protocol):
            panels=panel_data(words,protocol)
            audit=[list(row[-1].values()) for row in panels]
            choices={name:select(panels,fixture,protocol) for name,fixture in protocol['fixtures'].items()}
            print(json.dumps(dict(labels=label,audit=audit,choices=choices),separators=(',',':')),file=report)
    (args.output/'protocol.txt').write_text(sha256(frozen).hexdigest()+'\n')


if __name__=='__main__':
    main()
