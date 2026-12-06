"""Select presentation examples; no new cache/operand simulation."""
import json
from pathlib import Path
import sys
report=json.loads(Path(sys.argv[1]).read_text())
selected=[]
for row in report['cases']:
    p=row['plan']
    if p['output_panels']==8 and p['channels'] in (512,1024) and row['cache_words'] in (16384,32768) and p['order']=='weight-context':
        selected.append(dict(channels=p['channels'],packing=p['packing'],cache_words=row['cache_words'],**row['result']))
print(json.dumps(selected,indent=2))
