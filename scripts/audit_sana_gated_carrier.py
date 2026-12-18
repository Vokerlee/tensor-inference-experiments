"""Measure receiver-weighted payloads at a native SANA matrix-to-vector cut."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from struct import iter_unpack
from zipfile import ZipFile

from contrast_operand_lowering import round_binary
from dyadic_activation_codebook import DyadicCodebook, E4M3FN
from gated_carrier_service import controls as clock_controls, replay
from gated_skip_sidecar import SIDECARS, controls as sidecar_controls, lower_signal
from whole_receiver_data import npy


ROOT = Path('reports/statistics/2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202')
PANEL = 128
CHANNELS = 1152
GRID_BITS = 64
WEIGHT_BITS = 4
EXTRA = 32
DIVISORS = (32, 64, 128, 256, 512)
CODEBOOKS = (
    ('int4', 66, DyadicCodebook(tuple(range(8)),0)),
    ('int8', 130, DyadicCodebook(tuple(range(128)),0)),
    ('e4m3', 130, E4M3FN),
)
RAW_BYTES = 2*PANEL
MODES = ('raw_axis', 'dyadic_gate', 'early_gate')
PROOFS = ('range', 'measured')


def check_bf16_word(word):
    return not (word & 65535) and (word >> 23) & 255 != 255


def grid(value):
    numerator, denominator = value.as_integer_ratio()
    shift = denominator.bit_length()-1
    assert shift <= GRID_BITS
    return numerator << (GRID_BITS-shift)


def read_lanes(archive, name, shape):
    header, data = npy(archive.read(name+'.npy'))
    assert header['descr']=='<f4' and header['shape']==shape
    assert all(check_bf16_word(word) for word, in iter_unpack('<I',data))
    return tuple(grid(value) for value, in iter_unpack('<f',data))


def native_rows():
    manifest = json.loads(gzip.decompress((ROOT/'report.json.gz').read_bytes()))
    assert manifest['status']=='complete' and manifest['read_only_capture_matches_native_bytes']
    for i,call in enumerate(manifest['calls']):
        blob = ROOT/call['arrays']
        assert sha256(blob.read_bytes()).hexdigest()==call['arrays_sha256']
        with ZipFile(blob) as archive:
            gate = read_lanes(archive,'gate',(1,CHANNELS))
            ref = read_lanes(archive,'native_projection_rows',(16,CHANNELS))
            skip = read_lanes(archive,'skip_rows',(16,CHANNELS))
        for row in range(16):
            band = slice(row*CHANNELS,(row+1)*CHANNELS)
            yield (i,row), gate,ref[band],skip[band]


def gate_weights(gate):
    largest = max(map(abs,gate)).bit_length()
    return tuple(min(WEIGHT_BITS,largest-abs(g).bit_length()) for g in gate)


def encoded_error(values, codebook):
    top = max(map(abs,values))
    shift = codebook.cover(top)
    common = max(0,-shift)
    quantized = codebook.codes_on_lattice(values,shift,common)
    # A lattice upper bound for nearest rounding inside the covering range.
    # Restrict to neighbor gaps intersecting the input magnitude interval.
    levels = tuple(x << (shift+common) for x in codebook.codes)
    peak = top << common
    max_gap = max((b-a for a,b in zip(levels,levels[1:]) if a<peak),default=0)
    return common, tuple(q-(x << common) for q,x in zip(quantized,values,strict=True)), max_gap


def packet_options(value, gate, skip, mode, exponents=None):
    if mode=='early_gate':
        source = tuple(g*x for g,x in zip(gate,value,strict=True))
        importance = (1,)*len(source)
        base_shift = 0
    else:
        costs = gate_weights(gate) if exponents is None else exponents
        if mode=='raw_axis':
            costs = (0,)*len(value)
        base_shift = WEIGHT_BITS if mode=='dyadic_gate' else 0
        source = tuple(x << (base_shift-cost) for x,cost in zip(value,costs,strict=True))
        importance = tuple(g << cost for g,cost in zip(gate,costs,strict=True))
    weight_energy = sum(a*a for a in importance)
    ref = sum((((s << GRID_BITS)+g*x) << EXTRA)**2 for g,x,s in zip(gate,value,skip,strict=True))
    options = []
    for name,payload,codebook in CODEBOOKS:
        common,delta,max_gap = encoded_error(source,codebook)
        shift = EXTRA-base_shift-common
        assert shift >= 1
        exact = sum(((a*b) << shift)**2 for a,b in zip(importance,delta,strict=True))
        bound = (max_gap << (shift-1))**2 * weight_energy
        assert exact<=bound
        options.append((payload,exact,bound,name))
    options.append((RAW_BYTES,0,0,'bf16'))
    return ref,options


def finite_carrier(value, gate, skip):
    """Compare two BF16 RNE vector operations using the same decoded inputs."""
    unit = -2*GRID_BITS-EXTRA
    products = [(g*x) << EXTRA for g,x in zip(gate,value,strict=True)]
    translated = [s << (GRID_BITS+EXTRA) for s in skip]

    def vector(source):
        return [round_binary(round_binary(x,unit,8,-133)+s,unit,8,-133)
                for x,s in zip(source,translated,strict=True)]

    ref = vector(products)
    errors = {'bf16':0}
    for name,_,book in CODEBOOKS:
        common,delta,_ = encoded_error(value,book)
        candidate = vector([u+((g*d) << (EXTRA-common)) for u,g,d in zip(products,gate,delta,strict=True)])
        errors[name] = sum((a-b)**2 for a,b in zip(ref,candidate,strict=True))
    return sum(x*x for x in ref),errors


def select(packets, divisor, proof, local, skip_lag=0, signal_sidecar=None):
    spent, choices, actual = 0,[],0
    total_ref = 0
    for i,(signal,options) in enumerate(packets):
        # The gate is available before these returns. The reference
        # prefix is available only through the last timely skip panel.
        if i>=skip_lag:
            delayed = packets[i-skip_lag][0]
            if signal_sidecar is not None:
                delayed -= signal_sidecar[i-skip_lag]
            total_ref += delayed
        if signal_sidecar is not None:
            total_ref += signal_sidecar[i]
        if local:
            budget = signal if not skip_lag else 0
        else:
            budget = total_ref - spent
        metric = 2 if proof=='range' else 1
        cost,error,bound,fmt = min((item for item in options if item[metric]==0 or
                                   divisor**2*item[metric]<=budget),
                                  key=lambda item:(item[0],item[metric],item[3]))
        charge = bound if proof=='range' else error
        spent += divisor**2*charge
        actual += error
        choices.append((cost,fmt,charge,error))
    assert divisor**2*actual <= sum(x[0] for x in packets)
    return choices


def controls():
    checked = 0
    tiny = DyadicCodebook(tuple(range(4)),0)
    for value in product(range(-7,8),repeat=2):
        c,delta,gap = encoded_error(value,tiny)
        assert all(2*abs(d)<=gap for d in delta)
        checked += 1
    for gate,value,skip in product(product(range(-2,3),repeat=2),repeat=3):
        data = tuple(tuple(x << GRID_BITS for x in row) for row in (value,gate,skip))
        for mode in MODES:
            packet = packet_options(*data,mode)
            for lag in (0,1):
                select([packet],32,'range',False,lag)
            checked += 1
    return checked


def evaluate(gate, value, skip):
    candidates = {}
    sidecar = []
    for mode in MODES:
        packets = []
        for j in range(0,CHANNELS,PANEL):
            band = slice(j,j+PANEL)
            packets.append(packet_options(value[band],gate[band],skip[band],mode))
        results = []
        for divisor in DIVISORS:
            for proof in PROOFS:
                for local,lag in ((True,0),(False,0),(False,1),(False,3),(False,9)):
                    chosen = select(packets,divisor,proof,local,lag)
                    results.append(dict(divisor=divisor,proof=proof,local=local,lag=lag,
                                        payload=[x[0] for x in chosen],formats=[x[1] for x in chosen]))
        candidates[mode] = results
        if mode!='raw_axis':
            continue
        for name,groups,signed in SIDECARS:
            credits = []
            for i,(signal,_) in enumerate(packets):
                band = slice(i*PANEL,(i+1)*PANEL)
                left = tuple(x << GRID_BITS for x in skip[band])
                right = tuple(x*g for x,g in zip(value[band],gate[band],strict=True))
                credit = lower_signal(left,right,groups,signed) << (2*EXTRA)
                assert 0<=credit<=signal
                credits.append(credit)
            for divisor,proof,lag in product(DIVISORS,PROOFS,(1,3,9)):
                chosen = select(packets,divisor,proof,False,lag,credits)
                sidecar.append(dict(summary=name,divisor=divisor,proof=proof,lag=lag,
                                    bytes_per_panel=4*groups*(1+signed),
                                    payload=[x[0] for x in chosen],formats=[x[1] for x in chosen]))
    return dict(modes=candidates,sidecar=sidecar)


def schedules(rows):
    results = []
    for lag,lanes,link,lead in product((1,3,9),(16,32,64,128),(16,32,64,128),(0,16)):
        base = replay([256]*9,lag,0,lanes,link,lead,False)
        samples = []
        for row in rows:
            delayed, = [x for x in row['modes']['raw_axis'] if x['proof']=='range' and
                        x['divisor']==128 and not x['local'] and x['lag']==lag]
            norm, = [x for x in row['sidecar'] if x['proof']=='range' and x['divisor']==128 and
                     x['summary']=='norm1' and x['lag']==lag]
            full = replay(delayed['payload'],lag,0,lanes,link,lead)
            early = replay(norm['payload'],lag,4,lanes,link,lead)
            samples.append((full,early))
        cases = []
        for name,position in (('delayed',0),('norm1',1)):
            vectors = [pair[position] for pair in samples]
            cases.append(dict(mode=name, less_than_raw=sum(r['last']<base['last'] for r in vectors),
                              equal_to_raw=sum(r['last']==base['last'] for r in vectors),
                              mean_ticks=sum(r['last'] for r in vectors)/len(vectors),
                              mean_first=sum(r['first'] for r in vectors)/len(vectors),
                              max_carrier=max(r['carrier_peak'] for r in vectors),
                              max_product=max(r['product_peak'] for r in vectors),
                              max_queue=max(r['queue_peak'] for r in vectors),
                              max_joint=max(r['joint_peak'] for r in vectors),
                              meta_lead=max(r['metadata_lead'] for r in vectors)))
        results.append(dict(lag=lag,lanes=lanes,link=link,lead=lead,raw_last=base['last'],profiles=cases,
                            paired_earlier=sum(a['last']>b['last'] for a,b in samples),
                            paired_later=sum(a['last']<b['last'] for a,b in samples)))
    return results


def check_finite(rows):
    audits = []
    for ((i,j),gate,value,skip), result in zip(native_rows(),rows,strict=True):
        assert (i,j)==(result['call'],result['row'])
        packets = []
        for read in range(0,CHANNELS,PANEL):
            part = slice(read,read+PANEL)
            packets.append(finite_carrier(value[part],gate[part],skip[part]))
        reference = sum(signal for signal,_ in packets)
        cases = []
        for record in result['modes']['raw_axis']+result['sidecar']:
            error = sum(p[fmt] for fmt,(_,p) in zip(record['formats'],packets,strict=True))
            label = {k:v for k,v in record.items() if k not in ('formats','payload','bytes_per_panel')}
            cases.append(dict(**label,over_limit=record['divisor']**2*error>reference))
        audits.append(dict(call=i,row=j,checks=cases))
    return audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg = parser.parse_args()
    checks = controls()
    results = [dict(call=i,row=j,**evaluate(g,v,s)) for (i,j),g,v,s in native_rows()]
    assert len(results)==896
    arg.output.parent.mkdir(parents=True,exist_ok=True)
    arg.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks,sidecar_controls=sidecar_controls(),
                                                        calendar_controls=clock_controls(),records=results,service=schedules(results),
                                                        finite=check_finite(results)),
                                                   allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
