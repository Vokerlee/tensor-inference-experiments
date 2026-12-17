"""Audit the price and discrimination of coarse candidate-code observations."""

import argparse
import gzip
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from audit_packet_permutation_orbit import ROOT, DIVISORS, PACKET_WIDTH, gemm_results, wan_results
from code_observation_prefix import (allocate_prefixes, allocation_controls, arrival, credited_arrival,
                                     service_controls, symbols)
from packet_permutation_orbit import extremes, refine


PRIOR = ROOT / 'reports/statistics/2026-12-17-packet-permutation-orbit'


def candidate_endpoints(direction, residuals, labels, tags, vectors, codes, encode_permutation,
                        error_at_receiver, realized, fixed_codes=False):
    values = []
    for scalar, path in extremes(direction,residuals,labels):
        a,b = encode_permutation(path)
        np.testing.assert_array_equal(a,vectors[:,path])
        np.testing.assert_array_equal(b,codes[:,path])
        if fixed_codes:
            np.testing.assert_array_equal(b,codes)
        np.testing.assert_array_equal(tags,tags[:,path])
        error, ref = error_at_receiver(a,b)
        values.append(dict(scalar=scalar,error=error,reference=ref,
                           realizes=[k for k in DIVISORS if ref>0 and error*k<=ref]))
    return dict(width=values[1]['scalar']-values[0]['scalar'],extrema=values,
                flipped=[k for k in realized if any(k not in x['realizes'] for x in values)],
                movable=int(np.sum(np.bincount(labels)[labels]>1)))


def measure(vectors, codes, encode_permutation, error_at_receiver, layout_plan, *, raw, unit, route, fmt, **context):
    packed, bits, decoded = symbols(raw, route, fmt, unit, PACKET_WIDTH)
    np.testing.assert_array_equal(decoded, codes)
    channel, direction, plans = layout_plan
    residuals = vectors-codes
    base_error, reference = error_at_receiver(vectors, codes)
    realized = [k for k in DIVISORS if reference>0 and base_error*k<=reference]
    result = {}
    prices = {}
    widths = sorted({0, 1, 2, 3, 4, bits})
    for observed in widths:
        priced = {str(service): arrival(len(packed), observed, packed.shape[1], service)
                  for service in (8, 32, 128)}
        for service, cost in priced.items():
            cost['credit']={str(c):credited_arrival(len(packed),observed,packed.shape[1],int(service),c)
                            for c in (64,256)}
        prices[str(observed)] = priced
    for parts, layout, base in plans:
        if (parts, layout) not in ((1, 'contiguous'), (4, 'balanced')):
            continue
        records = {}
        previous = None
        previous_extrema = None
        for observed in widths:
            tags = packed >> (bits-observed)
            labels = refine(base, tags)
            if previous is not None:
                for key in range(int(labels.max()) + 1):
                    old = previous[labels == key]
                    assert np.all(old == old[0])
            previous = labels
            observed_case = candidate_endpoints(direction,residuals,labels,tags,vectors,codes,encode_permutation,
                                                error_at_receiver,realized,observed==bits)
            lo,hi = (row['scalar'] for row in observed_case['extrema'])
            if previous_extrema is not None:
                assert lo >= previous_extrema[0]-1e-10 and hi <= previous_extrema[1]+1e-10
            previous_extrema = lo,hi
            records[str(observed)] = observed_case
        result[f'{layout}/{parts}'] = records
    allocated = {}
    if len(packed)>1:
        base = next(labels for parts,layout,labels in plans if (parts,layout)==(4,'balanced'))
        span = direction.reshape(len(packed),-1,PACKET_WIDTH)
        centered = span - span.mean(axis=-1,keepdims=True)
        energy = np.sum(centered**2,axis=-1)
        for budget in (4,8,12):
            static = allocate_prefixes(energy,bits,budget)
            tags = packed >> np.repeat(bits-static,PACKET_WIDTH,axis=1)
            labels = refine(base,tags)
            observed_case = candidate_endpoints(direction,residuals,labels,tags,vectors,codes,encode_permutation,
                                                error_at_receiver,realized)
            allocated[str(budget)] = dict(per_packet=static.tolist(),**observed_case)
    return dict(base_error=base_error, base_reference=reference, realized=realized, channel=channel, bits=bits,
                results=result, prices=prices, allocation=allocated)


def check_previous(rows):
    payload = (PRIOR/'evidence.zip').read_bytes()
    index = json.loads((PRIOR/'index.json').read_bytes())
    file, = [item for item in index['files'] if item['archive']=='evidence.zip']
    assert file['sha256']==sha256(payload).hexdigest() and file['bytes']==len(payload)
    with ZipFile(PRIOR/'evidence.zip') as archive:
        old = json.loads(gzip.decompress(archive.read('report.json.gz')))
    refs = {(r['domain'],r['identity'],r['route'],r['format']):r for r in old['records']}
    for row in rows:
        r = refs[row['domain'],row['identity'],row['route'],row['format']]
        assert row['channel']==r['channel'] and row['realized']==r['realized']
        np.testing.assert_allclose((row['base_error'],row['base_reference']),
                                   (r['base_error'],r['base_reference']),rtol=2e-11)
        for layout, observations in row['results'].items():
            for bits, mode in (('0','group-tuples'),(str(row['bits']),'same-codes')):
                cut = observations[bits]
                previous = r['results'][layout][mode]
                np.testing.assert_allclose(cut['width'],previous['width'],rtol=2e-10,atol=1e-14)
                assert cut['flipped']==previous['flipped']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    verified, allocated=service_controls(), allocation_controls()
    rows=list(chain(wan_results(measure), gemm_results(measure)))
    assert len(rows)==144
    check_previous(rows)
    for route, fmt in sorted({(x['route'],x['format']) for x in rows}):
        selected = [r for r in rows if (r['route'],r['format'])==(route,fmt)]
        for layout in selected[0]['results']:
            for k in selected[0]['results'][layout]:
                ratios=[r['results'][layout][k]['width']/r['results'][layout]['0']['width'] for r in selected]
                counts=[sum(d in r['results'][layout][k]['flipped'] for r in selected) for d in DIVISORS]
                extra=selected[0]['prices'][k]['32']['extra_ticks']
                print(route,fmt,layout,k,round(median(ratios),6),counts,extra,flush=True)
        for budget in selected[0]['allocation']:
            widths=[r['allocation'][budget]['width']/r['results']['balanced/4']['0']['width'] for r in selected]
            counts=[sum(d in r['allocation'][budget]['flipped'] for r in selected) for d in DIVISORS]
            print(route,fmt,'nonuniform',budget,round(median(widths),6),counts,flush=True)
    args.output.resolve().relative_to(ROOT/'results')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(dict(records=rows, service_controls=verified, allocation_controls=allocated),allow_nan=False).encode(),mtime=0))
    print(f'Checked {len(rows)} frozen code-prefix comparisons and {verified} credit traces.',flush=True)


if __name__=='__main__':
    main()
