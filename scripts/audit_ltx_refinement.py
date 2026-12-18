"""Check reversible return staging on archived LTX half-inverse panels."""

import argparse
from array import array
import gzip
import json
from pathlib import Path

from audit_ltx_return_cut import frozen_quality, score
from ltx_banked_lowering_schedule import MODES, load_ledger
from ltx_common_mode_gate import NATIVE, read_files
from ltx_inverse_precision_state import read_operator
from ltx_lowering_receiver_comparison import ARCHIVE
from ltx_norm2_lowering_comparison import normal
from ltx_return_codec import horizontal, spatial
from ltx_return_refinement import choose_suffix, controls, expand, packet, summary, word
from ltx_refinement_service import controls as clock_controls, timing
from ltx_sparse_result_frontier import archive_row
from math import fsum


DIVISORS = (128,256)


def check_region(row,planes,bias,reference,quality):
    channels,regions = row['outputs'],row['samples']
    size = 32*channels
    baseline = array('f',[0])*size
    variants = {(k,keep):array('f',[0])*size for k in DIVISORS for keep in ('whole','selective')}
    items = []
    for tile in range(8):
        offset = archive_row(MODES[1],0,regions,tile,0)
        positions = [archive_row(MODES[0],0,1,tile,k) for k in range(4)]
        for p in range(0,channels,128):
            addresses = [(r*regions*8+offset)*channels+p for r in range(16)]
            half = horizontal([planes[a:a+128] for a in addresses])
            b = bias[p:p+128]
            packets = [packet(values) for values in half]
            high = [expand(head) for head,_ in packets]
            exact = [expand(*encoded) for encoded in packets]
            assert all(list(map(word,x))==list(map(word,y)) for x,y in zip(exact,half,strict=True))
            stats = [summary(a,v) for a,v in zip(exact,high,strict=True)]
            base = spatial(exact,b)
            low = spatial(high,b)
            accepts,masks = {},{}
            costs = [len(tail) for _,tail in packets]
            for pos,values in zip(positions,base,strict=True):
                baseline[p*32+pos:(p+128)*32+pos:32] = array('f',values)
            for k in DIVISORS:
                accepts[k],masks[k] = choose_suffix(stats,b,k,costs,verify=True)
                partial = [x if masks[k]&(1<<i) else y for i,(x,y) in enumerate(zip(exact,high,strict=True))]
                for keep,output in (('whole',low if accepts[k] else base),('selective',spatial(partial,b))):
                    for pos,values in zip(positions,output,strict=True):
                        variants[k,keep][p*32+pos:(p+128)*32+pos:32] = array('f',values)
            items.append(dict(tile=tile,panel=p//128,tail=costs,admitted=accepts,selective=masks))
    signal = fsum(x*x for p in range(32) for x in normal(baseline[p:size:32])[0])
    errors = {}
    extra = {}
    for (k,keep),out in variants.items():
        _,codec_error = score(out,baseline,channels)
        assert k*k*codec_error<=signal
        _,native = score(out,reference[:size],channels)
        scores = errors if keep=='whole' else extra
        scores[k] = dict(incremental=codec_error/signal,native=native/quality['reference']['norm2'])
    return dict(operator=row['operator'],channels=row['channels'],panels=channels//128,items=items,errors=errors,
                selective_errors=extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    checks = controls()+clock_controls()
    original = frozen_quality()
    ledger = load_ledger()
    encoded,native = read_files(ARCHIVE),read_files(NATIVE)
    cases = []
    for row in ledger['operators']:
        if not row['layer'].endswith('.conv1.conv'):
            continue
        planes,bias,reference,_,_ = read_operator(row,encoded,native)
        cases.append(check_region(row,planes,bias,reference,original[row['operator'],0]))
    assert len(cases)==20
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result = dict(controls=checks,cases=cases,service=timing(cases),
                  mask_controls=len(DIVISORS)*sum(len(c['items']) for c in cases))
    args.output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
