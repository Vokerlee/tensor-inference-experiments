"""Cross-model replay of finite gate-and-add panel allocation."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

from audit_sana_gated_carrier import PANEL, RAW_BYTES, read_lanes


ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / '2026-12-02-ltx-causal-projection-risk/ltx-native-main-projections-20261202'
DIVISORS = (128, 256)


def sibling(directory, file):
    path = ROOT / directory / file
    spec = importlib.util.spec_from_file_location(file,path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load():
    report = json.loads(gzip.decompress((CAPTURE/'report.json.gz').read_bytes()))
    assert report['status'] == 'complete' and report['native_repeat_matches_bytes']
    code = (CAPTURE/'installed_transformer.py').read_bytes()
    assert sha256(code).hexdigest() == report['installed_transformer_sha256']
    assert b'hidden_states = hidden_states + attn_hidden_states * gate_msa' in code
    assert b'hidden_states = hidden_states + ff_output * gate_mlp' in code
    calls = [x for x in report['calls'] if x['block'] % 4 == 0]
    assert len(calls) == 72
    for call in calls:
        width = call['output_shape'][-1]
        assert width == 4096 and width % PANEL == 0
        assert call['gate_dtype'] == 'torch.bfloat16'
        path = CAPTURE/call['arrays']
        assert sha256(path.read_bytes()).hexdigest() == call['arrays_sha256']
        with ZipFile(path) as arrays:
            gate = read_lanes(arrays,'gate_rows',(4,width))
            source = read_lanes(arrays,'native_projection_rows',(4,width))
            skip = read_lanes(arrays,'skip_rows',(4,width))
        yield call,gate,source,skip


def panel_order(gate, width):
    spans = range(0,width,PANEL)
    scores = [sum(x*x for x in gate[i:i+PANEL]) for i in spans]
    return sorted(range(len(scores)),key=lambda i:(-scores[i],i))


def first_panel(index, order):
    return [index] + [other for other in order if other != index]


def add_stats(stats, label, value, base):
    row = stats[label]
    row['rows'] += 1
    row['total'] += value
    row['better'] += value < base
    row['worse'] += value > base


def evaluate():
    finite = sibling('2026-12-18-sana-finite-order','replay.py')
    replay = sibling('2026-12-18-sana-early-credit-sources','service.py').replay
    data = []
    sizes, timings, skew = [defaultdict(lambda: defaultdict(int)) for _ in range(3)]
    for call,gates,values,skips in load():
        kind = call['operation']
        width = call['output_shape'][-1]
        common = panel_order(gates[:width],width)
        natural = list(range(width//PANEL))
        for row in range(4):
            start = row*width
            gate = gates[start:start+width]
            order = panel_order(gate,width)
            skew[kind]['rows'] += 1
            skew[kind]['same_as_call_order'] += order == common
            skew[kind]['top_panel_match'] += order[0] == common[0]
            packets = []
            for j in range(start,start+width,PANEL):
                span = slice(j,j+PANEL)
                packets.append(finite.packet(values[span],gates[span],skips[span]))
            orders = [('native',natural),('common_gate',common),('row_gate',order),('reverse',natural[::-1]),
                      ('last_first',first_panel(natural[-1],natural)),
                      ('gate_first',first_panel(common[0],natural))]
            total_reference = sum(x[0] for x in packets)
            first_energy = {key: packets[ranking[0]][0] for key,ranking in orders}
            for key, energy in first_energy.items():
                skew[kind][key+'_first_fraction_ppm'] += energy*10**6//max(1,total_reference)
            skew[kind]['gate_first_is_last'] += common[0] == natural[-1]
            outcomes = {}
            for divisor in DIVISORS:
                for method in ('exact','residual','radius'):
                    base = finite.route(packets,natural,divisor,method)
                    for label, proposal in orders:
                        result = finite.route(packets,proposal,divisor,method)
                        key = f'{divisor}/{method}/{label}'
                        outcomes[key] = result
                        add_stats(sizes,f'{kind}/{key}',result['cost'],base['cost'])
                if divisor != 256:
                    continue
                a = outcomes[f'{divisor}/residual/native']
                for lanes,link in ((64,32),(128,16)):
                    raw = replay(natural,['bf16']*len(natural),lanes,link,3,False,0,0,False)
                    for passes in (0,4):
                        native = replay(natural,a['modes'],lanes,link,3,False,passes,0,True)
                        for matching in (False,True):
                            case = f'{kind}/{lanes}/{link}/{int(matching)}/{passes}'
                            add_stats(timings,f'{case}/raw',raw['ticks'],raw['ticks'])
                            add_stats(timings,f'{case}/native',native['ticks'],raw['ticks'])
                            for label in ('common_gate','reverse','last_first','gate_first'):
                                selected = outcomes[f'{divisor}/residual/{label}']
                                ordered = replay(selected['order'],selected['modes'],lanes,link,3,matching,passes,1,True)
                                add_stats(timings,f'{case}/{label}',ordered['ticks'],raw['ticks'])
            data.append(dict(call=call['arrays'],row=row,reference=total_reference,
                             first_energy=first_energy,outcomes=outcomes))
    assert len(data) == 288
    return dict(payload=sizes,service=timings,gate_order=skew,data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    outcomes = evaluate()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(outcomes,separators=(',',':'),sort_keys=True).encode(),mtime=0))
    print('GATE',json.dumps(outcomes['gate_order'],sort_keys=True))
    for k,value in sorted(outcomes['payload'].items()):
        if '/256/' in k or '/residual/' in k:
            print('PAYLOAD',k,json.dumps(value,sort_keys=True))
    for k,value in sorted(outcomes['service'].items()):
        if '/128/16/' in k:
            print('TIMING',k,json.dumps(value,sort_keys=True))


if __name__ == '__main__':
    main()
