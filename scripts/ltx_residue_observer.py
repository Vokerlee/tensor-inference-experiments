"""Use low BF16 significand bits to bound delayed-numerator coding error."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import zipfile

from ltx_silu_retention import slope_bound
from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-residue-observer-20261216/protocol.json'
SQUARE5 = (0, 1, 4, 9, 16)
SQUARE9 = (0, 1, 4, 9, 16, 25, 36, 49, 64)


def unpack(word, grid_bits):
    sign = -1 if word & 0x8000 else 1
    field, fraction = divmod(word & 0x7fff, 128)
    assert field < 255
    return sign, (128 + fraction if field else fraction), grid_bits + (field - 134 if field else -133)


def delta(sign, significand, shift):
    if shift <= 0:
        return 0
    if shift >= 9:
        return -sign * significand
    step = 1 << shift
    remainder = significand & (step-1)
    upward = 2*remainder > step or (2*remainder == step and (significand >> shift) & 1)
    return sign * (step*upward-remainder)


def rung(sign, significand, exponent, header, floating):
    step = header-exponent
    if floating:
        step = max(significand.bit_length()-4, step-9)
    return delta(sign,significand,step)


def covering(peak, limit):
    if not peak:
        return 192
    position = peak.bit_length() - limit.bit_length()
    return position + int(peak > limit << position)


def sq_upper(residue, accuracy, lut):
    value = abs(residue)
    shift = max(0,value.bit_length()-accuracy)
    step = 1 << shift
    retained = (value+step-1) >> shift
    return lut[retained] << (2*shift)


def raw_vectors(protocol):
    for path, meta in protocol['archives'].items():
        blob = (ROOT/path).read_bytes()
        assert len(blob)==meta['bytes'] and sha256(blob).hexdigest()==meta['sha256']
        with zipfile.ZipFile(ROOT/path) as archive:
            shape, samples = read_array(archive,'native_regions','<f4')
        regions, channels, time, height, width = shape
        assert channels==protocol['channels']
        sites = time*height*width
        for region,site in product(range(regions),range(sites)):
            row = samples[region*channels*sites+site:(region+1)*channels*sites:sites]
            source = [struct.unpack('<I',struct.pack('<f',x))[0] for x in row]
            assert all((word & 65535)==0 for word in source)
            yield [meta['resolution'],meta['call'],region,site],[word>>16 for word in source]


def raw_panels(words,protocol):
    width = protocol['panel']
    grid_bits = protocol['grid_bits']
    source = [unpack(x,grid_bits) for x in words]
    energy = protocol['channels'] << (2*grid_bits)
    panels = []
    checks = sha256()
    counts = dict(nonzero_lanes=0, fp8_floor_tighter=0, fp8_normal_altered=0,
                  int4_lut5_inflated=0,int4_lut9_inflated=0,fp8_lut5_inflated=0,fp8_lut9_inflated=0)
    for start in range(0,len(words)-width,width):
        items = source[start:start+width]
        integers = [sign*(m << k) for sign,m,k in items]
        maximum = max(map(abs,integers))
        energy += protocol['epsilon_denominator']*sum(x*x for x in integers)
        variants = []
        for floating,capacity,label in ((False,7,'int4'),(True,448,'fp8')):
            scale = covering(maximum,capacity)
            assert -128<=scale-grid_bits<=127
            residuals = []
            for sign,m,exponent in items:
                code = rung(sign,m,exponent,scale,floating)
                checks.update(struct.pack('<h',code))
                values = (code<<exponent,(code*code)<<(2*exponent),
                          sq_upper(code,2,SQUARE5)<<(2*exponent),sq_upper(code,3,SQUARE9)<<(2*exponent))
                residuals.append(values)
                if floating and m:
                    counts['nonzero_lanes'] += 1
                    local = m.bit_length()-4
                    counts['fp8_floor_tighter'] += int(scale-exponent-9>max(0,local))
                    counts['fp8_normal_altered'] += int(delta(sign,m,local)!=code)
                for name,position in (('lut5',2),('lut9',3)):
                    counts[f'{label}_{name}_inflated'] += int(values[position]>values[1])
            variants.append(residuals)
        panels.append((energy,integers,variants))
    return panels,checks.hexdigest(),counts


def choices(panels,fixture,protocol):
    n,width = protocol['channels'],protocol['panel']
    eps = protocol['epsilon_denominator']
    rows = []
    coefficients = [fixture[i%len(fixture)] for i in range(n)]
    for index,(energy,inputs,residues) in enumerate(panels):
        affine = coefficients[index*width:(index+1)*width]
        targets = []
        for format_residues in residues:
            costs = [0,0,0]
            for x, (shift, *errors), (gain,bias) in zip(inputs,format_residues,affine,strict=True):
                top = x*gain+max(0,shift*gain)
                weight = gain*slope_bound('prefix',top,bias,energy,4*n*eps)
                for j,error in enumerate(errors):
                    costs[j] += weight*weight*error
            targets.append(costs)
        rows.append((energy,[(*costs,0) for costs in zip(*targets,strict=True)]))
    report = {}
    for tau,(key,index) in product(protocol['tolerance_denominators'],zip(protocol['policies'],range(3),strict=True)):
        charged = 0
        plan = []
        for energy,options in rows:
            select = next(j for j,loss in enumerate(options[index]) if (charged+loss)*eps*tau*tau <= energy*784)
            charged += options[index][select]
            plan.append(select)
        report.setdefault(str(tau),{})[key] = plan
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    protocol = json.loads(frozen)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'cases.jsonl').open('w',encoding='utf-8') as output:
        for labels,words in raw_vectors(protocol):
            panels,digest,counts = raw_panels(words,protocol)
            fixtures = {name:choices(panels,fixture,protocol) for name,fixture in protocol['fixtures'].items()}
            print(json.dumps(dict(labels=labels,residue_sha256=digest,counts=counts,fixtures=fixtures),separators=(',',':')),file=output)
    (args.output/'protocol.txt').write_text(sha256(frozen).hexdigest()+'\n')


if __name__ == '__main__':
    main()
