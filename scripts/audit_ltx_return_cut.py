"""Compare spatial and partly inverted result carriers on finite LTX data."""

import argparse
from array import array
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose
from pathlib import Path
from zipfile import ZipFile

from ltx_banked_lowering_schedule import load_ledger, MODES
from ltx_common_mode_gate import NATIVE, read_files
from ltx_inverse_precision_state import read_operator
from ltx_lowering_receiver_comparison import ARCHIVE
from ltx_norm2_lowering_comparison import CONFIG, normal
from ltx_return_codec import CODECS, CUTS, controls, horizontal, reconstructed, spatial
from ltx_return_cut_guard import DIVISORS as GUARD_BUDGETS, METHODS, charges, choose
from ltx_return_cut_service import ORDERS, controls as service_checks, guarded_service, service
from ltx_sparse_result_frontier import archive_row


BASE = Path('reports/statistics/2026-12-17-ltx-inverse-state-schedule')
FORMS = tuple((cut,name) for cut in CUTS for name in CODECS)


def frozen_quality():
    archive = BASE/'evidence.zip'
    manifest = json.loads((BASE/'index.json').read_text())
    row, = [x for x in manifest['files'] if x['archive']==archive.name]
    assert sha256(archive.read_bytes()).hexdigest()==row['sha256']
    with ZipFile(archive) as source:
        report = json.loads(gzip.decompress(source.read('schedule.json.gz')))
    return {(r['operator'],r['region']):r for r in report['precision']['records'] if 'norm2' in r['reference']}


def score(output, want, channels):
    raw = fsum((x-y)**2 for x,y in zip(output,want,strict=True))
    receiver = [normal(output[pos:channels*32:32])[0] for pos in range(32)]
    expected = [normal(want[pos:channels*32:32])[0] for pos in range(32)]
    norm = fsum((x-y)**2 for row,ref in zip(receiver,expected,strict=True) for x,y in zip(row,ref,strict=True))
    return raw,norm


def row_replay(data,products,bias,reference,direct,case,frozen):
    regions,lanes = data['samples'],data['outputs']
    size = lanes*32
    assert lanes%128==0
    start = size*case
    result = {key:array('f',[0])*size for key in FORMS}
    guards = {(cut,k,method):(array('f',[0])*size,Counter(),[]) for cut,k,method in
              product(CUTS,GUARD_BUDGETS,METHODS)} if case==0 else {}
    for t in range(8):
        offset = archive_row(MODES[1],case,regions,t,0)
        positions = [archive_row(MODES[0],0,1,t,k) for k in range(4)]
        for p in range(0,lanes,128):
            addresses = [(r*regions*8+offset)*lanes+p for r in range(16)]
            planes = [products[a:a+128] for a in addresses]
            half = horizontal(planes)
            b = bias[p:p+128]
            full = spatial(half,b)
            raw = [direct[start+p*32+s:start+(p+128)*32+s:32] for s in positions]
            local = {}
            for (cut,name),dest in result.items():
                vectors = reconstructed(planes,half,full,raw,b,cut,name)
                local[cut,name] = vectors
                for pos,values in zip(positions,vectors,strict=True):
                    dest[p*32+pos:(p+128)*32+pos:32] = array('f',values)
            if guards:
                carriers = {'direct':raw,'planes':planes,'half':half,'spatial':full}
                for cut,source in carriers.items():
                    decoded = {name:local[cut,name] for name in CODECS}
                    lower,menu = charges(cut,source,decoded['fp32'],b,decoded)
                    for k,method in product(GUARD_BUDGETS,METHODS):
                        name = choose(lower,menu,CUTS[cut],k,method)
                        dest,counts,choices = guards[cut,k,method]
                        counts[name] += 1
                        choices.append(name)
                        for pos,values in zip(positions,decoded[name],strict=True):
                            dest[p*32+pos:(p+128)*32+pos:32] = array('f',values)
    want = reference[start:start+size]
    for cut in ('planes','half'):
        assert result[cut,'fp32'].tobytes()==result['spatial','fp32'].tobytes()
    scores = {'/'.join(key):score(out,want,lanes) for key,out in result.items()}
    for key,source in (('direct/fp32','direct'),('spatial/fp32','horizontal32')):
        assert all(isclose(a,frozen['errors'][source][b],rel_tol=1e-11,abs_tol=1e-20)
                   for a,b in zip(scores[key],('spatial','norm2'),strict=True))
    decisions = []
    for (cut,k,method),(out,counts,choices) in guards.items():
        base = result[cut,'fp32']
        _,error = score(out,base,lanes)
        energy = fsum(x*x for p in range(32) for x in normal(base[p:lanes*32:32])[0])
        assert k*k*error<=energy
        native_error = score(out,want,lanes)[1]
        decisions.append(dict(cut=cut,divisor=k,method=method,counts=counts,error=error,
                              native_error=native_error,raw_bytes=CUTS[cut]*512*sum(counts.values()),
                              payload=sum(CUTS[cut]*CODECS[name]*n for name,n in counts.items()),formats=choices))
    row = dict(operator=data['operator'],region=case,lanes=lanes,errors=scores,
               signal=(frozen['reference']['spatial'],frozen['reference']['norm2']))
    return row,decisions


def schedules(geometry, results):
    profile = []
    summary = []
    for cap,issue,pitch,width in product((16,36,64,2048),(1,4),(1,4),(64,128,256)):
        traces = {}
        for channels,outputs in sorted(set(geometry.values())):
            options = {}
            for cut,name in FORMS:
                traceset = [service(channels,outputs//128,cut,name,order,issue,pitch,width,cap*1024)
                            for order in ORDERS]
                times = [trace for trace in traceset if trace is not None]
                if times:
                    options['/'.join((cut,name))] = min(times,key=lambda x:(x['ticks'],x['rhs'],x['order']))
            traces[channels,outputs] = options
        axis = dict(cap_kib=cap,issue=issue,pitch=pitch,width=width)
        profile.append(dict(**axis,geometry=[dict(channels=c,outputs=n,paths=v)
                                            for (c,n),v in traces.items()]))
        for divisor in (128,256):
            winners, eligible, pair = Counter(), Counter(), Counter()
            for row in results:
                timings = traces[geometry[row['operator']]]
                valid = [name for name,tr in timings.items()
                         if divisor**2*row['errors'][name][1]<=row['signal'][1]]
                eligible.update(valid)
                if not valid:
                    winners['none'] += 1
                    continue
                chosen = min(valid,key=lambda n:(timings[n]['ticks'],timings[n]['payload'],n))
                winners[chosen] += 1
                if 'direct/fp32' in valid:
                    baseline = timings['direct/fp32']
                    good = [name for name in valid if timings[name]['ticks']<=baseline['ticks']]
                    pair.update(name for name in good if timings[name]['payload']<=baseline['payload'])
            summary.append(dict(**axis,divisor=divisor,winners=winners,eligible=eligible,paired=pair))
    return profile,summary


def guarded_timing(geometry, guarded):
    out = []
    for row in guarded:
        channels,outputs = geometry[row['operator']]
        for choice in row['decisions']:
            if choice['divisor']!=128 or choice['method']=='observed':
                continue
            cut = choice['cut']
            for cap,width in product((16,36,64),(64,128)):
                opts = []
                order_menu = ('tile-major','weight-major/2','weight-major/4','weight-major/8')
                for order in order_menu:
                    trace = guarded_service(channels,outputs//128,cut,choice['formats'],order,
                                            width,cap*1024,3)
                    if trace is not None:
                        opts.append(trace)
                best = min(opts,key=lambda x:(x['ticks'],x['rhs'],x['order']))
                assert best['payload']==choice['payload']
                out.append(dict(operator=row['operator'],cut=cut,method=choice['method'],cap=cap,width=width,
                                trace=best))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg = parser.parse_args()
    checks = controls()+service_checks()
    original = frozen_quality()
    ledger = load_ledger()
    config = CONFIG.read_bytes()
    assert sha256(config).hexdigest()==ledger['checkpoint']['config_sha256']
    assert not any(json.loads(config)['decoder_inject_noise'])
    encoded,native = read_files(ARCHIVE),read_files(NATIVE)
    results = []
    geometry = {}
    guarded = []
    for data in ledger['operators']:
        if not data['layer'].endswith('.conv1.conv'):
            continue
        p,b,r,d,_ = read_operator(data,encoded,native)
        geometry[data['operator']] = (data['channels'],data['outputs'])
        for k in range(data['samples']):
            row,decisions = row_replay(data,p,b,r,d,k,original[data['operator'],k])
            results.append(row)
            if decisions:
                guarded.append(dict(operator=data['operator'],region=k,decisions=decisions))
        del p,b,r,d
    assert len(results)==105 and len({r['operator'] for r in results})==20
    traces,summary = schedules(geometry,results)
    adaptive = guarded_timing(geometry,guarded)
    arg.output.parent.mkdir(parents=True,exist_ok=True)
    result = dict(controls=checks,rows=results,bytes={'/'.join(pair):CUTS[pair[0]]*CODECS[pair[1]] for pair in FORMS},
                  traces=traces,summary=summary,guarded=guarded,adaptive=adaptive)
    arg.output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
