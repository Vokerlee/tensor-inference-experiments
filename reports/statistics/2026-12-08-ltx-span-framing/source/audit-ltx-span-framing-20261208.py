"""Independent field parser, domain enumeration and saved-program audit."""

from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from span_tag_private_20261208 import Shape, decode, encode


def reference_parse(shape, payload):
    widths = [(domain - 1).bit_length() for domain in
              (shape.panels, shape.rows, shape.groups)] + [1]
    text = ''.join(f'{byte:08b}' for byte in reversed(payload))
    if len(payload) != (sum(widths) + 7) // 8:
        raise ValueError('length')
    padding = len(text) - sum(widths)
    if '1' in text[:padding]:
        raise ValueError('padding')
    fields, cursor = [], padding
    for width in widths:
        fields.append(int(text[cursor:cursor + width] or '0', 2))
        cursor += width
    panel, row, index, prefix = fields
    if panel >= shape.panels or row >= shape.rows or index >= shape.groups:
        raise ValueError('domain')
    if not prefix and not index:
        raise ValueError('alias')
    return panel, row, 0 if prefix else index, index + 1


def reject(function, *args):
    try:
        function(*args)
    except (ValueError, TypeError):
        return
    raise AssertionError('malformed input accepted')


def main():
    root, ops = Path.cwd(), Path(__file__).resolve().parent
    old = root / 'reports/statistics/2026-12-08-ltx-deferred-return'
    sys.path.insert(0, str(old / 'source'))
    from deferred_return_metadata_private_20261208 import program, simulate
    trace_audit = runpy.run_path(str(old / 'source/audit-deferred-return-final-private-20261208.py'))['trace_audit']
    parent = root / 'results/ltx-span-framing-private-20261208/report.json'
    profile = json.loads(parent.read_text())
    numerical = json.loads(gzip.decompress((old / 'results/ltx-deferred-prefix-controls-private-20261208/report.json.gz').read_bytes()))
    previous = json.loads(gzip.decompress((old / 'results/ltx-deferred-return-metadata-v3-private-20261208/report.json.gz').read_bytes()))
    assert profile['status'] == numerical['status'] == previous['status'] == 'complete'
    enumerations = []
    for shape in (Shape(4,32,16), Shape(4,32,64), Shape(3,5,7), Shape(1,1,1)):
        valid = 0
        for value in range(256 ** shape.bytes):
            payload = value.to_bytes(shape.bytes, 'little')
            try:
                expected = reference_parse(shape, payload)
            except ValueError:
                reject(decode, shape, payload)
            else:
                assert decode(shape, payload) == expected
                assert encode(shape, expected) == payload
                valid += 1
        assert valid == shape.rows * shape.panels * (2 * shape.groups - 1)
        enumerations.append(dict(shape=[shape.rows,shape.panels,shape.groups],
                                 enumerated=256**shape.bytes,valid=valid))
    shape = Shape(3,5,7)
    for dimensions in ((0,1,1),(1,-1,1),(1,1,65537),(True,1,1),(1.0,1,1)):
        reject(Shape, *dimensions)
    malformed = [(0,0,1,3),(0,0,0,8),(5,0,0,1),(0,3,0,1),
                 (0,0,-1,1),(0,0,1,1),(0,0,True,2)]
    for span in malformed:
        reject(encode, shape, span)
    for payload in (b'', b'\x00', b'\x00\x00\x00', bytearray(b'\x01\x00')):
        reject(decode, shape, payload)
    programs, packets_checked = {}, 0
    records = {(row['call'],row['rounding'],row['label']): row for row in profile['programs']}
    for row in numerical['calls']:
        if row['cohort'] != 1 or row['shift_limit'] not in (4,8,None):
            continue
        rows, groups, columns = row['shape']
        shape = Shape(rows,columns//128,groups)
        options = [('fp32-compact' if row['shift_limit'] is None else f"integer-shift{row['shift_limit']}",
                    'fp32-compact' if row['shift_limit'] is None else 'integer',row['prefix_lengths'])]
        if row['shift_limit'] == 8:
            options += [('raw','raw',[[0]*shape.panels for _ in range(rows)]),
                        ('fp32-full','fp32-full',[[groups]*shape.panels for _ in range(rows)])]
        for label,mode,lengths in options:
            inputs = program(lengths,groups,mode)
            identity, wire, covered, count = hashlib.sha256(), hashlib.sha256(), {}, 0
            for _,_,outputs in inputs:
                for packet in outputs:
                    payload = encode(shape,packet)
                    restored = reference_parse(shape,payload)
                    assert restored == packet
                    panel,current,first,stop = restored
                    assert first == covered.get((panel,current),0)
                    covered[panel,current] = stop
                    identity.update(json.dumps(packet,separators=(',',':')).encode()+b'\n')
                    count += 1
                    if label not in ('raw','fp32-full'):
                        wire.update(payload)
                        packets_checked += 1
            assert len(covered) == shape.rows*shape.panels and set(covered.values()) == {groups}
            key = row['call'],row['rounding'],label
            recorded = records[key]
            header = 0 if label in ('raw','fp32-full') else shape.bytes
            assert recorded['header_sha256'] == wire.hexdigest()
            assert recorded['returns'] == count and recorded['header_bytes'] == header*count
            assert recorded['tag_bytes'] == shape.bytes == 2
            programs[key] = len(inputs), count, sum(item[1] for item in inputs), identity.hexdigest(), header
    assert len(programs) == len(records) == 120
    assert packets_checked == profile['tagged_packet_roundtrips'] == 44834
    old_cases = {(row['call'],row['rounding'],row['label'],row['offered'],row['updates'],row['fifo'],row['control_bytes']):row for row in previous['cases']}
    aggregate, comparisons = {}, Counter()
    for row in profile['cases']:
        result = row['result']
        key = row['call'],row['rounding'],row['label']
        received, returned, updated, sha, header = programs[key]
        assert (result['received'],result['returns'],result['update_events'],result['output_order_sha256']) == (received,returned,updated,sha)
        assert result['header_bytes_per_packet'] == header
        assert result['maximum_fifo'] <= row['fifo'] and result['maximum_pending'] <= 2
        assert result['opportunities'] >= max(returned*max(1,(header+row['control_bytes']-1)//row['control_bytes']),
                                               (received+row['offered']-1)//row['offered'],
                                               (updated+row['updates']-1)//row['updates'])
        old_case = old_cases[key+(row['offered'],row['updates'],row['fifo'],row['control_bytes'])]
        assert row['old_opportunities'] == old_case['result']['opportunities']
        assert row['inventory'] == old_case['inventory'] and row['reserved_bytes'] == sum(row['inventory'].values())
        delta = result['opportunities'] - row['old_opportunities']
        comparisons['shorter' if delta < 0 else 'equal' if delta == 0 else 'longer'] += 1
        if row['control_bytes'] == 8 or header == 0:
            assert all(value == old_case['result'][field] for field,value in result.items() if field != 'header_bytes_per_packet')
        summary_key = f"{row['label']}/offered{row['offered']}/updates{row['updates']}/fifo{row['fifo']}/control{row['control_bytes']}"
        aggregate.setdefault(summary_key,Counter()).update({name:result[name] for name in profile['totals'][summary_key]})
    assert len(profile['cases']) == 2880
    assert {key:dict(value) for key,value in aggregate.items()} == profile['totals']
    traces, rejected = 0, 0
    for lengths,groups,mode in (([[2],[4]],4,'integer'),([[2],[4]],4,'fp32-compact'),([[4],[4]],4,'fp32-full'),([[0],[0]],4,'raw')):
        inputs = program(lengths,groups,mode)
        for capacity in (1,2,4):
            for offered in (1,5):
                for updates in (1,2):
                    for control in (1,8):
                        header = 2 if mode in ('integer','fp32-compact') else 0
                        result = simulate(inputs,capacity=capacity,offered=offered,updates=updates,header_bytes=header,control_bytes=control,trace=True)
                        trace_audit(inputs,result,capacity,offered,updates,header,control)
                        traces += 1
                        if mode == 'integer' and capacity==1 and offered==5 and updates==2 and control==1:
                            mutation_source = inputs,result
    inputs,result = mutation_source
    for field in ('sent','accepted','queued','header_remaining'):
        bad = copy.deepcopy(result)
        if field in ('sent','accepted'):
            next(row for row in bad['trace'] if row[field])[field] = []
        else:
            bad['trace'][0][field] += 1
        try:
            trace_audit(inputs,bad,1,5,2,2,1)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError('mutated trace accepted')
    output = root / 'results/ltx-span-framing-audit-20261208'
    output.mkdir(exist_ok=False)
    report = dict(status='complete',**source_provenance(root,['array_evidence_audit.py']),
                  prototype_sha256=digest(Path(__file__)),tag_source_sha256=digest(ops/'span_tag_private_20261208.py'),
                  parent=dict(path=str(parent.relative_to(root)),sha256=digest(parent)),
                  checks=dict(domain_enumerations=enumerations,malformed_cases=16,programs=len(programs),
                              tagged_packets=packets_checked,profile_cases=len(profile['cases']),comparisons=dict(comparisons),
                              small_full_traces=traces,rejected_trace_mutations=rejected),
                  representative_totals={key:value for key,value in profile['totals'].items() if '/offered5/updates4/fifo4/' in key})
    save_report(output/'report.json',report)
    print(json.dumps(report['checks'],indent=2),flush=True)


if __name__ == '__main__':
    main()
