"""Saved pilot replay of logical JSON bytes, not measured filesystem writes."""

import json
import argparse
from pathlib import Path
import resource

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository',type=Path,default=Path.cwd())
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
root=args.repository.resolve()
path=root/args.source
source = json.loads(path.read_text())
assert source['status'] == 'complete'
final_cases = source['cases']
report = {key: value for key, value in source.items() if key not in ('cases','maximum_rss_kib','elapsed_seconds')}
report.update(status='running',phase='load',cases=[])

def size(value):
    return len((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())

old_bytes = new_full = size(report)
old_writes = new_full_writes = 1
journal_bytes = journal_records = 0
for case in final_cases:
    record = dict(mode=case['mode'],status='running',layers=[])
    report['cases'].append(record)
    report['phase'] = case['mode']
    n = size(report)
    old_bytes += n;new_full += n
    old_writes += 1;new_full_writes += 1
    if case['layers']:
        journal_bytes += len((json.dumps(dict(mode=case['mode'],report_sha256='0'*64))+'\n').encode())
        journal_records += 1
    for layer in case['layers']:
        record['layers'].append(layer)
        old_bytes += size(report);old_writes += 1
        journal_bytes += len((json.dumps(layer,separators=(',',':'),allow_nan=False)+'\n').encode())
        journal_records += 1
    report['cases'][-1] = case
    n = size(report)
    old_bytes += n;new_full += n
    old_writes += 1;new_full_writes += 1
report.update(status='complete',phase='complete',maximum_rss_kib=source['maximum_rss_kib'],elapsed_seconds=source['elapsed_seconds'])
n = size(report)
old_bytes += n;new_full += n
old_writes += 1;new_full_writes += 1
result=dict(status='complete',source=str(path.relative_to(root)),
            previous_full_report_writes=old_writes,previous_logical_json_bytes=old_bytes,
            journalled_full_report_writes=new_full_writes,journalled_full_report_bytes=new_full,
            journal_records=journal_records,journal_logical_bytes=journal_bytes,
            proposed_total_logical_bytes=new_full+journal_bytes,
            reduction_fraction=1-(new_full+journal_bytes)/old_bytes,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=['Reconstructed JSON serialization sizes using final saved records and the visible callback order, not a measured syscall/VHD/block allocation trace.',
                         'The current candidate journal header is a size placeholder, not an implemented format or a durability guarantee.',
                         'This can reduce future logical write demand but does not reclaim current Windows VHD allocation or establish the cause of host-space jumps.'])
p=args.output.resolve();assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
