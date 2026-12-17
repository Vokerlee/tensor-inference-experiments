"""Find jointly code- and Gram-invariant BF16 witnesses for paired Wan outputs."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_packet_permutation_orbit import ROOT, DIVISORS, wan_results
from coupled_cell_reflection import controls, search


def measure(vectors, codes, encode_permutation, error_at_receiver, layout_plan, *, raw, unit, route, fmt, maps,
            source_shift):
    before, signal = error_at_receiver(vectors, codes)
    realized = [d for d in DIVISORS if signal>0 and d*before<=signal]
    cases = {}
    for parts, layout, labels in layout_plan[2]:
        if (parts, layout) not in ((1,'contiguous'),(4,'balanced')):
            continue
        result = search(raw,fmt,route,unit,source_shift,maps,labels,20261217,24)
        np.testing.assert_allclose(result['original'][:2],(before,signal),rtol=2e-10,atol=1e-13)
        result['flip'] = [d for d in realized if d*result['final'][0]>result['final'][1]]
        cases[f'{layout}/{parts}']=result
    digest=sha256(json.dumps(raw,separators=(',',':')).encode()).hexdigest()
    return dict(base_error=before, base_reference=signal, realized=realized, input_sha256=digest, bf16_unit_exponent=source_shift-133, results=cases)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    test=controls()
    rows=list(wan_results(measure))
    assert len(rows)==48
    for route,fmt in sorted({(x['route'],x['format']) for x in rows}):
        selected=[x for x in rows if (x['route'],x['format'])==(route,fmt)]
        for setup in ('contiguous/1','balanced/4'):
            items=[x['results'][setup] for x in selected]
            print(route,fmt,setup,'accepted',sum(x['accepted'] for x in items),'worst',
                  max(x['final'][2]/max(x['original'][2],1e-300) for x in items),'flips',
                  [sum(k in x['flip'] for x in items) for k in DIVISORS],flush=True)
    args.output.resolve().relative_to(ROOT/'results')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(dict(records=rows, controls=test),
                                                                         allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
