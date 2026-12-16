"""Certify causal delayed-numerator coding against a modeled SiLU receiver."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, sqrt
from pathlib import Path
import zipfile

from ltx_rms_prefix import LEVELS, nearest
from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-silu-retention-20261216/protocol.json'
SLOPE_DENOMINATOR = 28


def load_vectors(protocol):
    grid = 1 << protocol['grid_bits']
    for path, meta in protocol['archives'].items():
        blob = (ROOT / path).read_bytes()
        assert len(blob) == meta['bytes'] and sha256(blob).hexdigest() == meta['sha256']
        with zipfile.ZipFile(ROOT / path) as archive:
            shape, samples = read_array(archive, 'native_regions', '<f4')
        regions, channels, time, height, width = shape
        assert channels == protocol['channels']
        area = time * height * width
        for region, pi in product(range(regions), range(area)):
            values = samples[region*channels*area+pi:(region+1)*channels*area:area]
            row = []
            for x in values:
                num, den = x.as_integer_ratio()
                assert grid % den == 0
                row.append(num * (grid // den))
            yield (meta['resolution'], meta['call'], region, pi), row


def carrier(values, menu, grid):
    peak = max(map(abs, values))
    scale_units = (1 << ((peak + (menu[-1] >> 9) - 1) // (menu[-1] >> 9) - 1).bit_length()) if peak else grid
    assert scale_units >= 512 and scale_units * (menu[-1] >> 9) >= peak
    levels = [value * (scale_units >> 9) for value in menu]
    decoded = [nearest(levels, abs(x)) * (-1 if x < 0 else 1) for x in values]
    return peak, levels, decoded


def slope_bound(mode, slope, shift2, budget, operator_factor):
    if mode == 'global':
        return 32
    if shift2 <= 0 and slope <= 0:
        return 14
    if mode == 'sign':
        return 32
    positive = max(0, slope)
    sq = operator_factor * positive * positive
    for cap2, numerator in ((0, 14), (1, 21), (2, 28)):
        if cap2 >= shift2 and sq <= (cap2-shift2)**2 * budget:
            return numerator
    return 32


def bucket_charge(profile, carrier_data, budget, factor):
    peak, levels, _ = carrier_data
    midpoints = [a+b for a,b in zip(levels, levels[1:])]
    gaps = [b-a for a,b in zip(levels, levels[1:])]
    result = 0
    for (signed_bin, gain, shift2), count in profile.items():
        if not signed_bin:
            continue
        power = abs(signed_bin)
        lo, hi = 1 << (power-1), min((1 << power)-1, peak)
        first = bisect_left(midpoints,2*lo)
        last = bisect_right(midpoints,2*hi)
        lq, hq = nearest(levels,lo), nearest(levels,hi)
        radius = max(abs(lo-lq),abs(hi-hq),(max(gaps[first:last],default=0)+1)//2)
        positive = signed_bin * gain > 0
        upper = max(hi,hq)*abs(gain) if positive else -min(lo,lq)*abs(gain)
        lbound = slope_bound('prefix',upper,shift2,budget,factor)
        result += count*(radius*gain*lbound)**2
    return result


def prepare(values, affine, data, budget, factor):
    _, _, decoded = data
    charges = dict(global_=0, sign=0, prefix=0)
    grouped = Counter()
    for x, q, (gain, shift2) in zip(values, decoded, affine, strict=True):
        upper = max(x*gain,q*gain)
        error2 = ((q-x)*gain)**2
        for key in charges:
            slope = slope_bound('global' if key=='global_' else key,upper,shift2,budget,factor)
            charges[key] += error2 * slope*slope
        group = abs(x).bit_length() * (-1 if x < 0 else 1)
        grouped[group,gain,shift2] += 1
    return [charges['global_'],charges['sign'],charges['prefix'],bucket_charge(grouped,data,budget,factor)]


def activation(x, gain, shift2, scale):
    z = x*scale*gain + shift2/2
    return z/(1+exp(-z))


def run(row, affine_list, protocol):
    grid = 1 << protocol['grid_bits']
    grid2 = grid*grid
    n = protocol['channels']
    qeps = protocol['epsilon_denominator']
    affine = [affine_list[i%len(affine_list)] for i in range(n)]
    panel = protocol['panel']
    budgets, charges, actual = [], [], []
    full = n*qeps*grid2 / (qeps*sum(z*z for z in row)+n*grid2)
    scale = sqrt(full)/grid
    budget = n*grid2
    widths = (panel//2+1,panel+1,2*panel)
    for start in range(0,n-panel,panel):
        values = row[start:start+panel]
        coords = affine[start:start+panel]
        budget += qeps*sum(z*z for z in values)
        budgets.append(budget)
        data = [carrier(values,levels,grid) for levels in LEVELS]
        envelope = [prepare(values,coords,one,budget,4*n*qeps) for one in data]
        charges.append([(*pair,0) for pair in zip(*envelope,strict=True)])
        wanted = [activation(x,g,b,scale) for x,(g,b) in zip(values,coords,strict=True)]
        errors = [fsum((ref-activation(q,g,b,scale))**2 for ref,q,(g,b) in zip(wanted,one[2],coords,strict=True))
                  for one in data]
        actual.append((*errors,0.0))
    report = {}
    for target, (index,policy) in product(protocol['tolerance_denominators'],enumerate(protocol['policies'])):
        loss = 0
        selection = []
        for available, charges_by_policy in zip(budgets,charges,strict=True):
            possible = charges_by_policy[index]
            selected = next(i for i,element in enumerate(possible)
                            if (loss+element)*qeps*target**2 <= available*SLOPE_DENOMINATOR**2)
            loss += possible[selected]
            selection.append(selected)
        measured = sqrt(fsum(values[choice] for values,choice in zip(actual,selection,strict=True))/n)
        report.setdefault(str(target),{})[policy] = dict(choices=selection,
                                                payload=sum(widths[i] for i in selection),
                                                observed_rms=measured)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    protocol = json.loads(frozen)
    args.output.mkdir(parents=True,exist_ok=False)
    count = 0
    with (args.output/'cases.jsonl').open('w',encoding='utf-8') as output:
        for labels,row in load_vectors(protocol):
            for name,fixture in protocol['fixtures'].items():
                values = run(row,fixture,protocol)
                print(json.dumps(dict(labels=labels,fixture=name,policies=values),separators=(',',':')),file=output)
                count += 1
    (args.output/'protocol.txt').write_text(sha256(frozen).hexdigest()+'\n')
    print(f'Evaluated {count} SiLU retention cases',flush=True)


if __name__ == '__main__':
    main()
