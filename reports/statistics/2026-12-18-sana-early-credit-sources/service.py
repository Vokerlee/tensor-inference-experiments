"""Price a panel permutation with and without independently ordered skip service."""
import argparse
from collections import defaultdict
import gzip
from itertools import product
import json
from pathlib import Path

from audit_sana_gated_carrier import CODEBOOKS, PANEL, RAW_BYTES
from gated_carrier_service import ceil, fifo, reserved

SIZE = {name: cost for name, cost, _ in CODEBOOKS} | {'bf16': RAW_BYTES}


def replay(order, formats, lanes, link, lag, matching, extra, command, dynamic):
    count = len(order)
    vector = ceil(PANEL, lanes)
    matrix = [command + 4*i for i in range(count)]
    skip = [4*(lag + i) for i in range(count)] if matching else [4*(lag + p) for p in order]
    payload = [SIZE[formats[i]] for i in order]
    if dynamic:
        observed = fifo(matrix, [2*vector]*count)
        checked = fifo([max(t,s) for t,s in zip(observed,skip,strict=True)], [(1+extra)*vector]*count)
        packed = fifo(checked, [vector if size < RAW_BYTES else 0 for size in payload])
        raw_peak = reserved(matrix,packed,[RAW_BYTES]*count)
    else:
        assert all(size == RAW_BYTES for size in payload)
        packed = matrix
        raw_peak = 0
    delivered = fifo(packed,[ceil(size,link) for size in payload])
    final = fifo([max(t,s) for t,s in zip(delivered,skip,strict=True)], [2*vector]*count)
    peak = reserved(packed,delivered,payload)
    if dynamic:
        peak = reserved(matrix+packed,packed+delivered,[RAW_BYTES]*count+payload)
    return dict(ticks=final[-1], packing_peak=peak, raw_peak=raw_peak)


def controls():
    seq = [0,1,2]
    base = replay(seq,['bf16']*3,64,32,1,False,0,0,False)
    assert base['ticks'] >= 3 * ceil(RAW_BYTES,32)
    assert replay(list(reversed(seq)),['bf16']*3,64,32,1,True,0,0,False) == base
    assert replay(seq,['int4']*3,64,32,1,False,4,0,True)['ticks'] > replay(
        seq,['int4']*3,64,32,1,False,0,0,True)['ticks']


def study(rows):
    summaries = defaultdict(lambda: defaultdict(int))
    for lanes, link, lag, matching, extra, command in product((64,128),(16,32),(0,3),(False,True),(0,4),(0,1)):
        label = f'{lanes}/{link}/{lag}/{int(matching)}/{extra}/{command}'
        for row in rows:
            native, gate = (row['results'][name] for name in ('native_order','order/gate'))
            count = len(native['order'])
            raw = replay(native['order'], ['bf16']*count, lanes, link, lag, False, 0, 0, False)
            current = replay(native['order'],native['formats'],lanes,link,lag,False,extra,0,True)
            ordered = replay(gate['order'],gate['formats'],lanes,link,lag,matching,extra,command,True)
            record = summaries[label]
            record['rows'] += 1
            for name, result in [('raw',raw),('native',current),('gate',ordered)]:
                record[name+'_ticks'] += result['ticks']
                record[name+'_peak'] = max(record[name+'_peak'], result['packing_peak'])
            record['gate_faster_native'] += ordered['ticks'] < current['ticks']
            record['gate_slower_native'] += ordered['ticks'] > current['ticks']
            record['gate_faster_raw'] += ordered['ticks'] < raw['ticks']
            record['gate_slower_raw'] += ordered['ticks'] > raw['ticks']
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    controls()
    rows = json.loads(gzip.decompress(args.payload.read_bytes()))['data']
    assert len(rows) == 896
    results = study(rows)
    args.output.write_bytes(gzip.compress(json.dumps(results,sort_keys=True).encode(),mtime=0))
    for profile in ('64/32/3/0/0/0','64/32/3/1/0/0','64/32/3/1/0/1',
                    '64/32/3/1/4/0','128/16/3/1/0/1','128/16/3/1/4/1'):
        print('PROFILE',profile,json.dumps(results[profile],sort_keys=True))


if __name__ == '__main__':
    main()
