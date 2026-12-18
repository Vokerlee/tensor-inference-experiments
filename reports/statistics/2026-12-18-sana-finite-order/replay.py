"""Conservative BF16 rounding allowances without candidate rounding passes."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import io
import importlib.util
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_sana_gated_carrier import (
    CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, RAW_BYTES, encoded_error, finite_carrier, native_rows,
)
from contrast_operand_lowering import round_binary

UNIT = -2 * GRID_BITS - EXTRA
SIZE = {name: size for name,size,_ in CODEBOOKS} | {'bf16': RAW_BYTES}
DIVISORS = (128,256)


def rounding_radius(magnitude):
    assert magnitude >= 0
    shift = max(0, magnitude.bit_length() - 8, -133 - UNIT)
    return 1 << (shift - 1) if shift else 0


def receiver(product, skip):
    return round_binary(round_binary(product, UNIT, 8, -133) + skip, UNIT, 8, -133)


def bound(center, radius, skip, reference):
    """Enclose the rounded candidate with product in [center-radius,center+radius]."""
    first = rounding_radius(abs(center) + radius)
    second = rounding_radius(abs(center + skip) + radius + first)
    return abs(center + skip - reference) + radius + first + second


def controls():
    unit = 1 << (-133 - UNIT)
    values = range(-520, 521, 31)
    for x in values:
        for s in (-1000, -513, -1, 0, 3, 512, 1031):
            center, skip = x * unit, s * unit
            ref = receiver(center, skip)
            radius = 5 * unit
            top = bound(center, radius, skip, ref)
            for sign in (-1, 0, 1):
                assert abs(receiver(center + sign * radius, skip) - ref) <= top


def packet(values, gate, skip):
    source = [(g*x) << EXTRA for g,x in zip(gate,values,strict=True)]
    residual = [s << (GRID_BITS+EXTRA) for s in skip]
    ref = [receiver(x,s) for x,s in zip(source,residual,strict=True)]
    raw_energy = sum(y*y for y in ref)
    exact, actual = finite_carrier(values,gate,skip)
    assert exact == raw_energy
    results = {'bf16': {'exact': 0, 'residual': 0, 'radius': 0}}
    for name,_,book in CODEBOOKS:
        common, deltas, gap = encoded_error(values,book)
        assert EXTRA > common
        total_radius = total_residual = 0
        for g,delta,x,s,y in zip(gate,deltas,source,residual,ref,strict=True):
            excursion = abs(g)*gap << (EXTRA-common-1)
            change = (g*delta) << (EXTRA-common)
            assert abs(change) <= excursion
            total_radius += bound(x,excursion,s,y)**2
            total_residual += bound(x+change,0,s,y)**2
        assert actual[name] <= total_residual <= total_radius
        results[name] = dict(exact=actual[name], residual=total_residual, radius=total_radius)
    return raw_energy, results


def route(packets, order, divisor, method):
    account = error = reference = cost = 0
    modes = [''] * len(order)
    for j in order:
        signal, options = packets[j]
        reference += signal
        remaining = reference - account
        def charge(bounds):
            if method == 'interval':
                return bounds[method][divisor] + signal
            return divisor**2*bounds[method]
        selected = min((name for name, bounds in options.items()
                        if charge(bounds) <= remaining),
                       key=lambda name: (SIZE[name], charge(options[name]), name))
        account += charge(options[selected])
        error += divisor**2 * options[selected]['exact']
        cost += SIZE[selected]
        modes[j] = selected
        assert error <= account <= reference
    return dict(cost=cost, scaled_error=error, reference=reference, modes=modes, order=order)


def prior_reports():
    path = Path(__file__).resolve().parents[1] / '2026-12-18-sana-early-credit-sources/evidence.zip'
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == 'cb4f22231ab07c0787d16093f352dd339cdfb07b0e5d2e8a4d8541f96167cc25'
    with ZipFile(io.BytesIO(payload)) as archive:
        rows = json.loads(gzip.decompress(archive.read('report.json.gz')))['data']
    return {(r['call'], r['row']): r['results'] for r in rows}


def sibling(directory, file):
    path = Path(__file__).resolve().parents[1] / directory / file
    spec = importlib.util.spec_from_file_location(file, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def service(records):
    replay = sibling('2026-12-18-sana-early-credit-sources', 'service.py').replay
    summary = defaultdict(lambda: defaultdict(int))
    for lanes,link,matching,passes,method in product(
            (64,128),(16,32),(False,True),(0,1,2,4,8),('residual','radius','interval')):
        key = f'{lanes}/{link}/{int(matching)}/{passes}/{method}'
        for row in records:
            template = f'256/{method}'
            normal, gate = (row['results'][f'{template}/{order}'] for order in ('native','gate'))
            raw = replay(normal['order'],['bf16']*len(normal['order']),lanes,link,3,False,0,0,False)
            base = replay(normal['order'],normal['modes'],lanes,link,3,False,passes,0,True)
            ordered = replay(gate['order'],gate['modes'],lanes,link,3,matching,passes,1,True)
            stats = summary[key]
            stats['rows'] += 1
            for name, result in [('raw',raw),('native',base),('gate',ordered)]:
                stats[name+'_ticks'] += result['ticks']
                stats[name+'_peak'] = max(stats[name+'_peak'], result['packing_peak'])
            stats['gate_faster_native'] += ordered['ticks'] < base['ticks']
            stats['gate_faster_raw'] += ordered['ticks'] < raw['ticks']
            stats['gate_slower_native'] += ordered['ticks'] > base['ticks']
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    controls()
    original = prior_reports()
    endpoint = sibling('2026-12-18-sana-finite-gate-intervals','replay.py').packet
    data = []
    summary = defaultdict(lambda: defaultdict(int))
    for (call,row),gate,values,skip in native_rows():
        packets = []
        gate_norms = []
        for off in range(0, CHANNELS, PANEL):
            span = slice(off,off+PANEL)
            computed = packet(values[span],gate[span],skip[span])
            reference, cells = endpoint(values[span],gate[span],skip[span])
            assert reference == computed[0]
            for option in cells:
                computed[1][option['name']]['interval'] = option['joint']
            packets.append(computed)
            gate_norms.append(sum(g*g for g in gate[span]))
        old = original.pop((call,row))
        orders = {'native': list(range(len(packets))),
                  'gate': sorted(range(len(packets)),key=lambda i:(-gate_norms[i],i))}
        record = {}
        for divisor in DIVISORS:
            for method in ('exact','residual','radius','interval'):
                base = route(packets,orders['native'],divisor,method)
                for label, order in orders.items():
                    result = route(packets,order,divisor,method)
                    if method == 'exact' and divisor == 256:
                        previous = old['native_order' if label == 'native' else 'order/gate']
                        assert result['cost'] == previous['bytes'] and result['modes'] == previous['formats']
                    key = f'{divisor}/{method}/{label}'
                    record[key] = result
                    stats = summary[key]
                    stats['rows'] += 1
                    stats['bytes'] += result['cost']
                    stats['less'] += result['cost'] < base['cost']
                    stats['more'] += result['cost'] > base['cost']
        data.append(dict(call=call,row=row,results=record))
    assert not original and len(data) == 896
    costed = service(data)
    for k in ('64/32/1/0/residual','64/32/1/2/residual','64/32/0/0/residual',
              '128/16/1/2/residual','128/16/1/4/residual','128/16/1/4/radius',
              '128/16/1/4/interval'):
        print('PROFILE',k,json.dumps(costed[k],sort_keys=True))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(summary=summary,service=costed,data=data),
                                                     sort_keys=True,separators=(',',':')).encode(),mtime=0))
    print('TOTALS',json.dumps(summary,sort_keys=True))


if __name__ == '__main__':
    main()
