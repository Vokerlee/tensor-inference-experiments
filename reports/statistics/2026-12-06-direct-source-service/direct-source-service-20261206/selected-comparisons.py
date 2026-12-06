"""Select fixed examples from completed service and parent inventory."""
import json
from pathlib import Path
import sys
report=json.loads(Path(sys.argv[1]).read_text())
parent=json.loads(Path(sys.argv[2]).read_text())
selected=[]
for row in report['cases']:
    p=row['plan']
    if p['output_panels']==8 and p['channels'] in (512,1024) and p['order']=='weight-context':
        old=parent['cases'][row['index']]['result']
        selected.append(dict(channels=p['channels'],packing=p['packing'],cache_words=row['cache']['words'],lru_reads=old['source_read_words'],no_cache_source_bank_steps=old['serial_source_bank_steps_lower_bound'],**row['result']))
print(json.dumps(selected,indent=2))
