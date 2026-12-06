"""Select unchanged and padded raw examples from completed evidence."""
import json
from pathlib import Path
import sys
r=json.loads(Path(sys.argv[1]).read_text())
rows=[dict(channels=x['plan']['channels'],packing=x['plan']['packing'],padding=x['source_cell_padding'],cache_words=x['cache']['words'],no_cache_phases=x['no_cache_source_service_phases'],**x['result']) for x in r['cases'] if x['plan']['output_panels']==8 and x['plan']['channels'] in(512,1024) and x['plan']['order']=='weight-context']
print(json.dumps(rows,indent=2))
