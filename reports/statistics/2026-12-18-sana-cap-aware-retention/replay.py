"""Audit buffer feasibility, immutable spill, and a matched offline lower bound."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_sana_gated_carrier import CHANNELS, PANEL, RAW_BYTES, native_rows

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'2026-12-18-sana-single-panel-and-centered-receiver'
CAPS = (1536, 2048)
DIVISOR = 256


def load_parent():
    spec = importlib.util.spec_from_file_location('centered_replay',PARENT/'replay.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frozen = (PARENT/'evidence.zip').read_bytes()
    assert sha256(frozen).hexdigest() == '834e8144fa7053a6da6bdef5540ceeb1b6ef3149ae60f5669f7479f4ba695d52'
    with ZipFile(io.BytesIO(frozen)) as archive:
        rows = json.loads(gzip.decompress(archive.read('report.json.gz')))['data']
    return module,{(r['call'],r['row']):r['records'] for r in rows}


def profiles(packets, outputs, order, sizes):
    count = total = squares = 0
    confidence = []
    cost_limit = 4*DIVISOR**4
    threshold = 4*DIVISOR**2-1
    for j in order:
        (_,options), y = packets[j], outputs[j]
        count += len(y)
        total += sum(y)
        squares += sum(v*v for v in y)
        energy = count*squares - total**2
        allowed = threshold*energy//(count*cost_limit)
        confidence.append((allowed,[(sizes[name],option['residual']) for name,option in options.items()]))
    return confidence


def no_spill(rows, cap):
    """Minimum final size of any non-spilling allocation, or None."""
    states = {0:0}
    for allowed, options in rows:
        updated = {}
        for live, previous in states.items():
            for size, error in options:
                cargo = size if size < RAW_BYTES else 0
                candidate = previous + error
                total = live+size
                if live+RAW_BYTES+cargo <= cap and candidate <= allowed:
                    if candidate < updated.get(total,candidate+1):
                        updated[total] = candidate
        states = updated
        if not states:
            return None
    return min(states)


def optimal_spill(rows,cap,upper):
    """Minimize external bytes written, also read once after collection."""
    states = {(0,0):0}
    for allowed, options in rows:
        updated = {}
        for (live,cold),previous in states.items():
            for size,error in options:
                cargo = size if size < RAW_BYTES else 0
                candidate = previous+error
                if live+RAW_BYTES+cargo > cap or candidate > allowed:
                    continue
                for new_state in ((live+size,cold),(live,cold+size)):
                    if new_state[1] > upper:
                        continue
                    if candidate < updated.get(new_state,candidate+1):
                        updated[new_state] = candidate
        states = updated
        assert states
    return min(cold for live,cold in states)


def minimum_subset(records, shortage):
    accumulated = {0: ()}
    for size, index in sorted(records):
        for total, trail in tuple(accumulated.items()):
            candidate = trail + ((size,index),)
            existing = accumulated.get(total+size)
            if existing is None or (len(candidate),candidate) < (len(existing),existing):
                accumulated[total+size] = candidate
    return accumulated[min(total for total in accumulated if total >= shortage)]


def online_spill(result,cap,sizes,subset=False):
    """Spill a known largest record only when allocating the next slot."""
    previous = []
    cold = []
    peak = 0
    for index in result['order']:
        size = sizes[result['modes'][index]]
        for extra in (RAW_BYTES,RAW_BYTES + (size if size < RAW_BYTES else 0)):
            while sum(value for value,_ in previous)+extra > cap:
                shortage = sum(value for value,_ in previous)+extra-cap
                victims = minimum_subset(previous,shortage) if subset else (max(previous),)
                for victim in victims:
                    previous.remove(victim)
                    cold.append(victim)
            peak = max(peak,sum(value for value,_ in previous)+extra)
        previous.append((size,index))
    assert peak <= cap and sum(e[0] for e in previous+cold) == result['cost']
    assert len({index for _,index in previous+cold}) == len(result['order'])
    return sum(size for size,_ in cold),peak,[i for _,i in cold]


def controls():
    identical = [(0,[(66,0),(RAW_BYTES,0)])]*2
    assert no_spill(identical,RAW_BYTES+66) == RAW_BYTES+66
    assert no_spill(identical,RAW_BYTES+132) == 132
    assert optimal_spill(identical,RAW_BYTES+66,132) == 0
    narrow_only = [(0,[(66,0)])]*2
    assert no_spill(narrow_only,RAW_BYTES+66) is None
    assert optimal_spill(narrow_only,RAW_BYTES+66,132) == 66
    assignment = dict(order=[0,1],modes=['int4','int4'],cost=132)
    assert online_spill(assignment,RAW_BYTES+66,{'int4':66}) == (66,322,[0])
    assert minimum_subset([(130,1),(66,2),(66,3)],132) == ((66,2),(66,3))


def study():
    controls()
    centered, archived = load_parent()
    finite,_ = centered.former()
    summary = defaultdict(lambda: defaultdict(int))
    data = []
    for (call,row),gate,x,skip in native_rows():
        packets, outputs = [],[]
        for start in range(0,CHANNELS,PANEL):
            span = slice(start,start+PANEL)
            arguments = (x[span],gate[span],skip[span])
            packets.append(finite.packet(*arguments))
            outputs.append(centered.rounded_lanes(*arguments)['bf16'])
        results = archived.pop((call,row))
        evidence = {}
        for name in ('native','fixed3'):
            selected = results[name]['mixed']
            budgets = profiles(packets,outputs,selected['order'],centered.SIZE)
            error = 0
            for index,(allowed,_) in zip(selected['order'],budgets,strict=True):
                error += packets[index][1][selected['modes'][index]]['residual']
                assert error <= allowed
            for cap in CAPS:
                key = f'{name}/{cap}'
                exact = no_spill(budgets,cap)
                spill,peak,evicted = online_spill(selected,cap,centered.SIZE)
                assert (spill > 0) == (selected['out_of_place'] > cap)
                compact,compact_peak,compact_evicted = online_spill(selected,cap,centered.SIZE,subset=True)
                assert (compact > 0) == (spill > 0)
                cold = 0 if exact is not None else optimal_spill(budgets,cap,min(spill,compact))
                assert cold <= min(spill,compact)
                stat = summary[key]
                stat['rows'] += 1
                stat['greedy_fits'] += spill == 0
                stat['offline_fits'] += exact is not None
                stat['greedy_roundtrip_bytes'] += 2*spill
                stat['optimal_roundtrip_bytes'] += 2*cold
                stat['subset_roundtrip_bytes'] += 2*compact
                stat['subset_improves'] += compact < spill
                stat['subset_regresses'] += compact > spill
                stat['greedy_local_max'] = max(stat['greedy_local_max'],peak)
                stat['fewer_bytes_with_future'] += cold < spill
                stat['fixed_bf16_optimal_roundtrip'] += 2*RAW_BYTES*max(0,len(budgets)-cap//RAW_BYTES)
                evidence[key] = dict(greedy_spill=spill,minimum_spill=cold,no_spill_minimum=exact,
                                     peak=peak,evicted=evicted,certificate_error=error,
                                     subset_spill=compact,subset_peak=compact_peak,subset_evicted=compact_evicted)
        data.append(dict(call=call,row=row,evidence=evidence))
    assert not archived and len(data)==896
    return dict(summary=summary,data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    outcomes = study()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(outcomes,separators=(',',':'),sort_keys=True).encode(),mtime=0))
    print('TOTALS',json.dumps(outcomes['summary'],sort_keys=True))


if __name__ == '__main__':
    main()
