"""PRIVATE common-budget projection with exclusive prepared modes per orbit."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import convolution_context_headers as headers
from convolution_residency import Contract, Context, events
from joint_column_storage import JointColumnContract
from ordered_column_storage import execution_keys
from spatial_source_packet import align64

root = Path.cwd()
base = root/'reports/statistics/2026-12-08-coherent-equality/results/coherent-minus-current24-20261208'
label = 'coherent46-minus-fp16'
headers.CASES[label] = 'complex46'
_, methods = headers.read_campaign(base/'report.json.gz', [label])
item = methods[label]
source_modes = {}
raw_records = []
with gzip.open(base/'source-headers.jsonl.gz', 'rt') as stream:
    for line in stream:
        record = json.loads(line)
        raw_records.append(record)
        for group in record['groups']:
            k = group['source_identity']['shape'][-1]
            for i, orbit in enumerate(group['orbits']):
                coordinate = tuple(orbit['coordinate'])
                key = (record['layer'], group['channel_start'], coordinate)
                active = k <= 128 and len(orbit['code_support']) == 3 and all(
                    all(panel['orbits'][i]['weight_support']) for panel in group['panels']
                )
                if key in source_modes:
                    assert source_modes[key] == active
                source_modes[key] = active

banks = {layer: {} for layer in item['calls']}
for record in raw_records:
    layer, first = record['layer'], record['batch_start']
    n = item['calls'][layer]['output_shape'][1]
    total = item['calls'][layer]['input_shape'][-1]*item['calls'][layer]['input_shape'][-2]//16
    for group in record['groups']:
        k = group['source_identity']['shape'][-1]
        for panel in group['panels']:
            order = 0
            for orbit, weight in zip(group['orbits'], panel['orbits'], strict=True):
                enabled = source_modes[layer, group['channel_start'], tuple(orbit['coordinate'])]
                support = np.asarray(orbit['code_support'], bool)
                if enabled:
                    union = np.any(support[:2], axis=0).astype(np.uint8)
                    pieces = [(union, 2*k), (union, 2*k)]
                else:
                    pieces = [(row.astype(np.uint8)*int(w), k) for row,w in zip(support, weight['weight_support'], strict=True)]
                for piece,(rows,width) in enumerate(pieces):
                    key = (panel['panel_start'], group['channel_start'], order+piece)
                    if key not in banks[layer]:
                        banks[layer][key] = Context(*key, width, min(128,n-panel['panel_start']), np.zeros(total,np.uint8))
                    banks[layer][key].region_rows[first:first+len(rows)] = rows
                order += len(support)


def inventory(layer, contract, regions, packed, remove_prefix):
    call = item['calls'][layer]
    c,n = call['input_shape'][1],call['output_shape'][1]
    use = contract.footprint(c,n,regions)
    if not packed:
        return use
    # Exclusive per-orbit mode is uniform across all N panels, so old qs banks
    # need not coexist with the packed source. Keep all old support metadata.
    raw_width = packed_width = 0
    all_complex_packed = True
    any_packed = False
    for start in range(0,c,256):
        k = min(256,c-start)
        for coordinate,pieces in [
            (tuple(o['coordinate']),len(o['code_support']))
            for record in raw_records if record['layer']==layer
            for group in record['groups'] if group['channel_start']==start
            for o in group['orbits']
        ][:26]:
            selected = source_modes[layer,start,coordinate]
            raw_width += pieces*(256 if contract.memory.padded_source else k)
            packed_width += (256 if contract.memory.padded_source else 2*k) if selected else pieces*(256 if contract.memory.padded_source else k)
            any_packed |= selected
            if pieces==3:
                all_complex_packed &= selected
    assert use['argument']['source_code_bytes']==align64(regions*raw_width)
    use['argument']['source_code_bytes'] = align64(regions*packed_width)
    # Declared extra control and one packed input scratch; no free routing.
    use['argument']['packed_mode_descriptor_bytes'] = align64(16*len([key for key,v in source_modes.items() if key[0]==layer and v]))
    use['argument']['packed_input_scratch_bytes'] = 256*int(any_packed)
    if remove_prefix and all_complex_packed:
        use['result']['raw_prefix_bytes'] = 0
        use['result']['prefix_tag_reservation_bytes'] = 0
    use['argument_peak_bytes'] = sum(use['argument'].values())
    use['result_peak_bytes'] = sum(use['result'].values())
    return use


def maximum(layer,contract,packed,remove_prefix):
    call=item['calls'][layer];total=call['input_shape'][-1]*call['input_shape'][-2]//16
    lo,hi=0,min(total,contract.region_limit)
    while lo<hi:
        mid=(lo+hi+1)//2;use=inventory(layer,contract,mid,packed,remove_prefix)
        if use['argument_peak_bytes']<=contract.memory.argument_bytes and use['result_peak_bytes']<=contract.memory.result_bytes:lo=mid
        else:hi=mid-1
    assert lo>0
    return lo,inventory(layer,contract,lo,packed,remove_prefix)


results=[]
for argument_bytes,result_bytes in ((2**21,2**21),(2**19,2**21),(2**20,2**21)):
    for padded in (True,False):
        contract=JointColumnContract(memory=Contract(argument_bytes,result_bytes,padded_source=padded,queue_vectors=32))
        rows=[]
        for layer,call in item['calls'].items():
            cases={}
            for mode in ('baseline','packed-keep-prefix','packed-direct-components'):
                packed=mode!='baseline';remove=mode=='packed-direct-components'
                cohort,use=maximum(layer,contract,packed,remove)
                contexts=tuple(banks[layer].values()) if packed else item['contexts'][layer]
                work=events('complex46',contexts,cohort,1,'lru',execution_keys=execution_keys(contexts))
                # Context reorder/packing never changes the number of logical rows.
                assert len(contexts)>0
                cases[mode]=dict(cohort=cohort,inventory=use,events=work)
            rows.append(dict(layer=layer,cases=cases))
        keys=('array_vectors','valid_macs','pe_program_events','pe_program_padded_code_bytes','pe_program_useful_code_bytes','backing_fetch_useful_code_bytes')
        totals={mode:{key:sum(row['cases'][mode]['events'][key] for row in rows) for key in keys} for mode in rows[0]['cases']}
        results.append(dict(argument_bytes=argument_bytes,result_bytes=result_bytes,padded_source=padded,layers=rows,totals=totals))
        print('BUDGET',argument_bytes,padded,json.dumps(totals),flush=True)

out=root/'results/packed-complex-budget-private-20261208';out.mkdir(exist_ok=False)
result=dict(status='complete',prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_report_sha256=hashlib.sha256((base/'report.json.gz').read_bytes()).hexdigest(),source_headers_sha256=hashlib.sha256((base/'source-headers.jsonl.gz').read_bytes()).hexdigest(),cases=results,limitations=['PRIVATE projected common-budget/cache counts from complete existing CURRENT headers, not a new numerical forward or native physical datapath.', 'Exclusive static mode for each complex orbit/Kgroup is uniform over all output panels; all three prepared old supports must be live. This conservative policy avoids retaining two source families.', 'One shared packed2K LHS replaces old3K forms; all old support bytes and scales remain reserved. Two2K weight contexts replace threeK contexts; padded physical context slot is unchanged.', 'Extra16byte per selected orbit mode descriptor and256byte packed scratch are explicit reservations, not synthesized routing/controller costs. Encoder and all ordinary queue/RF/VPU reservations stay.', 'Prefix removal credited only in the distinct direct-component variant and only when every complex context of the layer is packed; numerical adapter/port execution still unimplemented.', 'Separate useful valid-MAC and context bytes from padded capacity. No bank service, energy, wall-time or novel-algorithm claim.'])
(out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
