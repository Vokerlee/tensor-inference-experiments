"""Preserve weak exact-recoding screens without duplicate source tensors."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

central=Path(__file__).resolve().parents[2];root=central/'code/tensor-inference-experiments';ops=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'scripts'))
from archive_campaign_directories import create
r=json.loads((root/'results/centered-carry-codes-20261207/report.json').read_text())
a=json.loads((root/'results/centered-carry-codes-audit-20261207/report.json').read_text())
assert r['status']==a['status']=='complete'
summaries=[]
for capture in (0,1):
 sums=defaultdict(lambda:defaultdict(lambda:defaultdict(int)))
 for o in r['operators']:
  if o['capture']!=capture:continue
  for g in o['groups']:
   for c in g['cases']:
    for scope in ('all_fine','fixed_s8'):
     for field,v in c[scope].items():sums[c['name']][scope][field]+=v
 summaries.append(dict(capture=capture,cases=sums))
extra=root/'results/centered-carry-evidence-20261207';extra.mkdir(exist_ok=False)
(extra/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
(extra/'report.json').write_text(json.dumps(dict(status='complete',source_commit=r['experiments']['commit'],
 scope='48 frozen operators, all12 center/price variants, independent histogram decision/code checks. No new receiving product or NN forward.',
 audit_counts={k:a[k] for k in ('source_values_checked','decisions_checked','operators_checked')}),indent=2)+'\n')
for name in ('run_centered_carry_queue.py','archive_centered_carry.py','centered-carry-queue-state.json','centered-carry-codes-20261207.log','centered-carry-codes-audit-20261207.log','centered-carry-all-tests.log'):
 os.link(ops/name,extra/name)
print(create(root/'results',[root/'results/centered-carry-codes-20261207',root/'results/centered-carry-codes-audit-20261207',extra],root/'reports/statistics/2026-12-07-centered-carry',hardlink_files=True))
