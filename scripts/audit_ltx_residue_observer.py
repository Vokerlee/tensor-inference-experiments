"""Check bitwise residues against decoded codebooks and prior SiLU choices."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import zipfile

from audit_ltx_silu_retention import source, table, possible_slope, search
from ltx_residue_observer import rung

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-residue-observer-20261216/protocol.json'


def bound(error, width):
    if not error:
        return 0
    exponent = 0
    limit = 1<<width
    while error>limit:
        error = (error+1)//2
        exponent += 1
    return error*error << (2*exponent)


def nearest_grid(value, stride):
    units, tail = divmod(value,stride)
    return (units+int(2*tail>stride or (2*tail==stride and units%2)))*stride


def reference_data(values,settings):
    width = settings['panel']
    grid = settings['grid_bits']
    epsilon_den = settings['epsilon_denominator']
    digest = sha256()
    totals=Counter({key:0 for key in ('nonzero_lanes','fp8_floor_tighter','fp8_normal_altered',
        'int4_lut5_inflated','int4_lut9_inflated','fp8_lut5_inflated','fp8_lut9_inflated')})
    energy = settings['channels'] << (2*grid)
    panels=[]
    for pos in range(0,len(values)-width,width):
        xs = values[pos:pos+width]
        energy += epsilon_den*sum(i*i for i in xs)
        errors=[]
        for kind,name in ((False,'int4'),(True,'fp8')):
            levels=table(xs,grid,kind)
            step = levels[1].bit_length()-1
            lane=[]
            for x in xs:
                compressed = search(levels,abs(x))*(-1 if x<0 else 1)
                exponent = max(grid-133,abs(x).bit_length()-8) if x else grid-133
                shift = compressed-x
                assert shift % (1<<exponent)==0
                signed = shift >> exponent
                digest.update(struct.pack('<h',signed))
                d = abs(signed)
                if kind and x:
                    totals['nonzero_lanes'] += 1
                    normal_grid = max(exponent,abs(x).bit_length()-4)
                    totals['fp8_floor_tighter'] += int(step>normal_grid)
                    totals['fp8_normal_altered'] += int(nearest_grid(abs(x),1<<normal_grid)!=abs(compressed))
                exact=d*d
                up5,up9 = [bound(d,k) for k in (2,3)]
                totals[f'{name}_lut5_inflated'] += int(up5>exact)
                totals[f'{name}_lut9_inflated'] += int(up9>exact)
                lane.append((compressed,exact<<(2*exponent),up5<<(2*exponent),up9<<(2*exponent)))
            errors.append(lane)
        panels.append((energy,xs,errors))
    return panels,digest.hexdigest(),dict(totals)


def edge_controls(settings):
    # Compare the exposed residue primitive to the finite nearest-even
    # table for sign, subnormal, midpoint, carry and finite-top cases.
    checked = 0
    grid = settings['grid_bits']
    fp8 = []
    for code in range(127):
        a,b = divmod(code,8)
        fp8.append(b if a==0 else (8+b) << (a-1))
    for encoding, tail, sign, floating, k in product((0,1,7,127,254),range(128),(-1,1),(False,True),range(-1,13)):
        mantissa = 128+tail if encoding else tail
        exponent = grid+encoding-134 if encoding else grid-133
        absolute = mantissa << exponent
        header = exponent+k
        unit = 1<<(header-9) if floating else 1<<header
        levels = [v*unit for v in (fp8 if floating else range(8))]
        if absolute > levels[-1]:
            continue
        candidate = rung(sign,mantissa,exponent,header,floating)
        reference = (search(levels,absolute)-absolute)*sign
        assert candidate << exponent == reference
        checked += 1
    return checked


def verify_choices(panels,fixture,result,prior,protocol):
    n, width = protocol['channels'],protocol['panel']
    epsilon = protocol['epsilon_denominator']
    affines = [fixture[k%len(fixture)] for k in range(n)]
    charges = []
    for k,(energy, xs, variants) in enumerate(panels):
        sums=[]
        for lane in variants:
            charge=[0,0,0]
            for x,(decoded,*parts),(g,b) in zip(xs,lane,affines[k*width:(k+1)*width],strict=True):
                l = possible_slope(max(x*g,decoded*g),b,energy,4*n*epsilon)
                for j,part in enumerate(parts):
                    charge[j] += part*(g*l)**2
            sums.append(charge)
        charges.append((energy,list(zip(*sums,strict=True))))
    for tolerance,(index,policy) in product(protocol['tolerance_denominators'],enumerate(protocol['policies'])):
        target=str(tolerance)
        selected = result[target][policy]
        assert len(selected)==len(panels) and all(choice in (0,1,2) for choice in selected)
        previous=0
        for (energy,options),choice in zip(charges,selected,strict=True):
            exposed = [*options[index],0]
            check = lambda error:(previous+error)*epsilon*tolerance*tolerance <= energy*784
            assert check(exposed[choice]) and not any(check(x) for x in exposed[:choice])
            previous += exposed[choice]
        if index==0:
            assert selected==prior[target]['prefix']['choices']
        yield tolerance,policy,selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args()
    frozen=PROTOCOL.read_bytes(); protocol=json.loads(frozen)
    assert (args.directory/'protocol.txt').read_text().strip()==sha256(frozen).hexdigest()
    previous=(ROOT/protocol['parent']).read_bytes()
    assert sha256(previous).hexdigest()==protocol['parent_sha256']
    with zipfile.ZipFile(ROOT/protocol['parent']) as archive:
        rows=[json.loads(line) for line in archive.read('cases.jsonl').splitlines()]
    lookup={(tuple(row['labels']),row['fixture']):row['policies'] for row in rows}
    totals=Counter(); summary=defaultdict(Counter); count=0
    widths=(protocol['panel']//2+1,protocol['panel']+1,protocol['panel']*2)
    with (args.directory/'cases.jsonl').open(encoding='utf-8') as stream:
        for meta,region,site,exact,values in source(protocol):
            assert exact==2
            labels=[meta['resolution'],meta['call'],region,site]
            row=json.loads(next(stream))
            assert row['labels']==labels
            panels,digest,counters=reference_data(values,protocol)
            assert row['residue_sha256']==digest and row['counts']==counters
            totals.update(counters)
            count+=1
            for name,fixture in protocol['fixtures'].items():
                for target,policy,choices in verify_choices(panels,fixture,row['fixtures'][name],lookup.pop((tuple(labels),name)),protocol):
                    actual=sum(widths[i] for i in choices)
                    ref=sum(widths[i] for i in row['fixtures'][name][str(target)]['exact_residue'])
                    for group in ('all',labels[1]):
                        entry=summary[name,group,target,policy]
                        entry['rows']+=1
                        entry['bytes']+=actual
                        entry['peak']=max(entry['peak'],actual)
                        entry['same_payload']+=int(actual==ref)
                        entry['more_payload']+=int(actual>ref)
    assert not lookup
    edges=edge_controls(protocol)
    items=[dict(fixture=k[0],call=k[1],tolerance=k[2],policy=k[3],**v)
           for k,v in sorted(summary.items(),key=lambda item:repr(item[0]))]
    report=dict(cases=count,edge_cases=edges,counters=dict(totals),summary=items,protocol_sha256=sha256(frozen).hexdigest())
    (args.directory/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {count} residue traces and {edges} finite codebook edge cases',flush=True)


if __name__=='__main__':
    main()
