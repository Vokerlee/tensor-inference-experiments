"""Rebuild causal SiLU certificates from native archives and exact integer tests."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose, sqrt, tanh
from pathlib import Path
import struct
import zipfile

from audit_ltx_rms_prefix import scaled_codes, search
from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-silu-retention-20261216/protocol.json'


def source(protocol):
    width = protocol['grid_bits']
    for path, meta in protocol['archives'].items():
        raw = (ROOT/path).read_bytes()
        assert len(raw) == meta['bytes'] and sha256(raw).hexdigest() == meta['sha256']
        with zipfile.ZipFile(ROOT/path) as archive:
            shape, data = read_array(archive,'native_regions','<f4')
        regions, channels, time, height, horizontal = shape
        area = time*height*horizontal
        for region,position in product(range(regions),range(area)):
            row = []
            for c in range(channels):
                idx = (region*channels+c)*area+position
                bits = struct.unpack('<I',struct.pack('<f',data[idx]))[0]
                assert bits & 65535 == 0  # exact BF16 fallback contract
                prefix, tail = divmod(bits & 0x7fffffff,1<<23)
                assert prefix < 255
                mantissa = (1<<23)+tail if prefix else tail
                shift = width+prefix-150 if prefix else width-149
                row.append((mantissa << shift)*(-1 if bits>>31 else 1))
            yield [meta['resolution'],meta['call'],region,position], row


def possible_slope(top, shift, credit, multiplier):
    if shift<=2 and (2-shift)**2*credit>=multiplier*max(0,top)**2:
        if shift<=1 and (1-shift)**2*credit>=multiplier*max(0,top)**2:
            if shift<=0 and shift**2*credit>=multiplier*max(0,top)**2:
                return 14
            return 21
        return 28
    return 32


def table(values, bits, floating):
    level = 448 if floating else 7
    maximum = max(map(abs, values))
    if maximum:
        exponent = maximum.bit_length()-level.bit_length()
        if (level<<exponent) < maximum:
            exponent += 1
        header = exponent - bits
    else:
        header = 0
    return scaled_codes(list(map(abs,values)),header,bits,floating)


def group_range(x, gain, shift, maximum, levels, available, multiplier):
    if x == 0:
        return 0
    lo = 1 << (abs(x).bit_length()-1)
    hi = min(2*lo-1,maximum)
    code_lo, code_hi = search(levels,lo),search(levels,hi)
    radius = max(abs(lo-code_lo),abs(hi-code_hi),
                 max(((right-left+1)//2 for left,right in zip(levels,levels[1:]) if 2*lo <= left+right <= 2*hi),default=0))
    sign = 1 if x * gain > 0 else -1
    slope = (max(hi,code_hi) if sign>0 else -min(lo,code_lo))*abs(gain)
    return (gain*radius*possible_slope(slope,shift,available,multiplier))**2


def prepare(row, fixture, protocol):
    n,panel = protocol['channels'],protocol['panel']
    width = protocol['grid_bits']
    grid = 1<<width
    qeps = protocol['epsilon_denominator']
    exact_energy = sum(z*z for z in row)
    mult = 4*n*qeps
    rationed = n*grid*grid
    denominator = sqrt(float(Fraction(n*qeps, qeps*exact_energy+n*grid*grid)))
    schedule = []
    for k in range(0,n-panel,panel):
        x = row[k:k+panel]
        a = [fixture[i%len(fixture)] for i in range(k,k+panel)]
        rationed += qeps*sum(z*z for z in x)
        peak = max(map(abs,x))
        entries = []
        for is_fp8 in (False,True):
            levels = table(x,width,is_fp8)
            q = [search(levels,abs(z))*(-1 if z<0 else 1) for z in x]
            global_loss = sign_loss = prefix_loss = bounded_loss = 0
            locations = {}
            for original,coded,(gain,shift) in zip(x,q,a,strict=True):
                d = ((original-coded)*gain)**2
                slope = max(original*gain,coded*gain)
                global_loss += 32**2*d
                sign_loss += (14 if slope<=0 and shift<=0 else 32)**2*d
                prefix_loss += possible_slope(slope,shift,rationed,mult)**2*d
                label = (abs(original).bit_length(),original<0,gain,shift)
                if label not in locations:
                    locations[label] = group_range(original,gain,shift,peak,levels,rationed,mult)
                bounded_loss += locations[label]
            assert prefix_loss <= bounded_loss and prefix_loss<=sign_loss<=global_loss
            def silu(v):
                return v*(1+tanh(v/2))/2
            loss = fsum((silu(p*gain*denominator+shift/2)-silu(z*gain*denominator+shift/2))**2
                        for p,z,(gain,shift) in zip(x,q,a,strict=True))
            entries.append((global_loss,sign_loss,prefix_loss,bounded_loss,loss))
        schedule.append((rationed,entries))
    return schedule


def audit_plan(measured, sequence, policy_index, tolerance, protocol):
    choices = measured['choices']
    assert len(choices)==len(sequence) and all(choice in (0,1,2) for choice in choices)
    qeps = protocol['epsilon_denominator']
    charged = 0
    squared = []
    for choice, (credit, options) in zip(choices,sequence,strict=True):
        candidates = [one[policy_index] for one in options]+[0]
        assert all((charged+x)*qeps*tolerance*tolerance>credit*784 for x in candidates[:choice])
        charged += candidates[choice]
        assert charged*qeps*tolerance*tolerance<=credit*784
        if choice<2:
            squared.append(options[choice][-1])
    rms = sqrt(fsum(squared)/protocol['channels'])
    assert rms<=1/tolerance+1e-12 and isclose(measured['observed_rms'],rms,rel_tol=1e-11,abs_tol=1e-13)
    width = protocol['panel']
    payload = sum((width//2+1,width+1,width*2)[choice] for choice in choices)
    assert measured['payload']==payload
    return rms,payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    digest = sha256(raw).hexdigest()
    assert (args.directory/'protocol.txt').read_text().strip()==digest
    summary = defaultdict(lambda:dict(cases=0,bytes=0,peak_bytes=0,max_rms=0.0,int4=0,fp8=0,exact=0))
    count = 0
    with (args.directory/'cases.jsonl').open(encoding='utf-8') as file:
        for labels,values in source(protocol):
            for name,fixture in protocol['fixtures'].items():
                recorded = json.loads(next(file))
                assert recorded['labels']==labels and recorded['fixture']==name
                sequence = prepare(values,fixture,protocol)
                for target, (index,policy) in product(protocol['tolerance_denominators'],enumerate(protocol['policies'])):
                    plan = recorded['policies'][str(target)][policy]
                    rms,payload = audit_plan(plan,sequence,index,target,protocol)
                    for group in ('all',labels[1]):
                        entry = summary[name,group,target,policy]
                        entry['cases'] += 1
                        entry['bytes'] += payload
                        entry['peak_bytes'] = max(entry['peak_bytes'],payload)
                        entry['max_rms'] = max(entry['max_rms'],rms)
                        entry['int4'] += plan['choices'].count(0)
                        entry['fp8'] += plan['choices'].count(1)
                        entry['exact'] += plan['choices'].count(2)
                    if count==0 and target==16 and index==0:
                        for broken in (dict(plan,payload=plan['payload']+1),dict(plan,choices=[-1]*len(sequence))):
                            try:
                                audit_plan(broken,sequence,index,target,protocol)
                            except AssertionError:
                                continue
                            raise AssertionError('Modified witness accepted')
                count += 1
        assert next(file,None) is None
    rows=[dict(fixture=k[0],call=k[1],tolerance=k[2],policy=k[3],**v)
          for k,v in sorted(summary.items(),key=lambda item:repr(item[0]))]
    report=dict(cases=count,protocol_sha256=digest,summary=rows,corruptions_rejected=2)
    (args.directory/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {count} affine-SiLU retention cases and two corrupted controls',flush=True)


if __name__ == '__main__':
    main()
