"""One-panel priority and a centered consumer on the same captured rows."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_sana_gated_carrier import (
    CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, RAW_BYTES, encoded_error, native_rows,
)
from contrast_operand_lowering import round_binary

DIVISOR = 256
SIZE = {name: size for name,size,_ in CODEBOOKS} | {'bf16': RAW_BYTES}
UNIT = -2 * GRID_BITS - EXTRA
ROOT = Path(__file__).resolve().parents[1]


def former():
    folder = ROOT/'2026-12-18-sana-finite-order'
    spec = importlib.util.spec_from_file_location('former',folder/'replay.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frozen = (folder/'evidence.zip').read_bytes()
    assert sha256(frozen).hexdigest() == '1c00d6e95ee783a5d99eff30b523ec03e0b3e4dc9459beb6f8ba95ab25589d0f'
    with ZipFile(io.BytesIO(frozen)) as archive:
        rows = json.loads(gzip.decompress(archive.read('report.json.gz')))['data']
    return module,{(r['call'],r['row']):r['results'] for r in rows}


def rounded_lanes(x, g, s):
    products = [(u * t) << EXTRA for u,t in zip(x,g,strict=True)]
    skip = [v << (GRID_BITS+EXTRA) for v in s]
    def finish(product, offset):
        prod = round_binary(product,UNIT,8,-133)
        return round_binary(prod+offset,UNIT,8,-133)
    result = {'bf16': [finish(u,v) for u,v in zip(products,skip,strict=True)]}
    for name,_,book in CODEBOOKS:
        common,delta,_ = encoded_error(x,book)
        result[name] = [finish(u+((t*d) << (EXTRA-common)),v)
                        for u,t,d,v in zip(products,g,delta,skip,strict=True)]
    return result


def centered(operands, order):
    cumulative = sum_ref = ref_sq = payload = error = 0
    pred_sq = pred_sum = product = 0
    modes = [''] * len(order)
    budget_scale = 4*DIVISOR**4
    budget_limit = 4*DIVISOR**2-1
    for j in order:
        (_,options), vectors = operands[j]
        ref = vectors['bf16']
        cumulative += len(ref)
        ref_sq += sum(x*x for x in ref)
        sum_ref += sum(ref)
        centered_prefix = ref_sq*cumulative - sum_ref**2
        assert centered_prefix >= 0
        choice = min((name for name, bounds in options.items()
                      if (error+bounds['residual'])*budget_scale*cumulative
                      <= budget_limit*centered_prefix),
                     key=lambda name:(SIZE[name],options[name]['residual'],name))
        error += options[choice]['residual']
        payload += SIZE[choice]
        modes[j] = choice
        candidate = vectors[choice]
        pred_sq += sum(x*x for x in candidate)
        pred_sum += sum(candidate)
        product += sum(x*y for x,y in zip(ref,candidate,strict=True))
    ref_norm = ref_sq*cumulative - sum_ref**2
    pred_norm = pred_sq*cumulative - pred_sum**2
    numerator = product*cumulative - sum_ref*pred_sum
    if not ref_norm:
        assert not pred_norm
    else:
        assert numerator > 0 and pred_norm > 0
        assert numerator**2*budget_scale >= (2*DIVISOR**2-1)**2*ref_norm*pred_norm
    return dict(cost=payload,modes=modes,order=order,
                centered_reference=ref_norm, reference_energy=ref_sq)


def first(index, order):
    return [index] + [j for j in order if j != index]


def buffered_peaks(result):
    commit = peak = copied = 0
    for index in result['order']:
        size = SIZE[result['modes'][index]]
        peak = max(peak, commit + RAW_BYTES)
        copied = max(copied, commit + RAW_BYTES + (size if size < RAW_BYTES else 0))
        commit += size
    assert commit == result['cost'] and peak >= commit
    return peak,copied


def summarize():
    module, saved = former()
    data = []
    summary = defaultdict(lambda: defaultdict(int))
    location = defaultdict(int)
    natural = list(range(CHANNELS//PANEL))
    for (call,row),gate,x,skip in native_rows():
        packets, values, norms = [], [], []
        for j in range(0,CHANNELS,PANEL):
            span = slice(j,j+PANEL)
            vec = (x[span],gate[span],skip[span])
            packed = module.packet(*vec)
            vectors = rounded_lanes(*vec)
            assert packed[0] == sum(y*y for y in vectors['bf16'])
            packets.append(packed)
            values.append(vectors)
            norms.append(sum(g*g for g in gate[span]))
        order = sorted(natural,key=lambda i:(-norms[i],i))
        location[order[0]] += 1
        modes = {'native': natural,'gate': order,'gate_first': first(order[0],natural),
                 'fixed3': first(3,natural),'last': first(natural[-1],natural),'mid': first(natural[len(natural)//2],natural),
                 'reverse': natural[::-1]}
        old = saved.pop((call,row))
        records = {}
        for label,ranking in modes.items():
            direct = module.route(packets,ranking,DIVISOR,'residual')
            mixed = centered(list(zip(packets,values,strict=True)),ranking)
            if label in ('native','gate'):
                usual = old[f'256/residual/{label}']
                assert direct['cost'] == usual['cost'] and direct['modes'] == usual['modes']
            records[label] = dict(direct=direct,mixed=mixed)
        for label, result in records.items():
            for kind, values_by_kind in result.items():
                stat = summary[f'{kind}/{label}']
                reference = records['native'][kind]['cost']
                cost = values_by_kind['cost']
                stat['rows'] += 1
                stat['bytes'] += cost
                stat['improves'] += cost < reference
                stat['regresses'] += cost > reference
                stat['completed_carrier_max'] = max(stat['completed_carrier_max'],cost)
                if kind == 'mixed':
                    inplace, copied = buffered_peaks(values_by_kind)
                    values_by_kind.update(in_place=inplace,out_of_place=copied)
                    stat['max_inplace'] = max(stat['max_inplace'],inplace)
                    stat['max_copied'] = max(stat['max_copied'],copied)
                    for cap in (1536,2048):
                        stat[f'completed_exceeds_{cap}'] += cost > cap
                        stat[f'inplace_exceeds_{cap}'] += inplace > cap
                        stat[f'copied_exceeds_{cap}'] += copied > cap
        data.append(dict(call=call,row=row,records=records))
    assert not saved and len(data) == 896
    return dict(summary=summary,location=dict(location),data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    outcomes = summarize()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(outcomes,separators=(',',':'),sort_keys=True).encode(),mtime=0))
    print('LOCATION',json.dumps(outcomes['location'],sort_keys=True))
    print('TOTALS',json.dumps(outcomes['summary'],sort_keys=True))


if __name__ == '__main__':
    main()
