"""Summarize completed outputs and offline range diagnostics; no new run."""
import collections
import json
from pathlib import Path
import sys
r=json.loads(Path(sys.argv[1]).read_text());a=json.loads(Path(sys.argv[2]).read_text())
w={k:sum(o['work'][k] for o in r['operators']) for k in r['operators'][0]['work']}
meta=collections.Counter();observed=collections.Counter();fixed=packed=width_meta=0
for o in a['operators']:
 for g in o['groups']:
  meta.update({int(k):v*o['output_panels'] for k,v in g['metadata_bound_width_histogram'].items()})
  observed.update({int(k):v*o['output_panels'] for k,v in g['observed_column_row_width_histogram'].items()})
  fixed+=g['fixed_i16_column_cache_bits']*o['output_panels']
  packed+=g['hypothetical_bound_payload_bits_per_column']*o['output_panels']
  width_meta+=g['hypothetical_width_metadata_bits']*o['output_panels']
zero_contexts=[dict(capture=o['capture'],layer=o['layer'],empty=sum(c['maximum_absolute_value']==0 for p in o['panels'] for g in p['producer_columns'] for c in g['columns']),columns=o['work']['columns_prepared']) for o in r['operators']]
print(json.dumps(dict(work=w,output_words=r['output_values_checked'],partials=r['partial_records_checked'],column_values_checked=a['column_values_checked'],peak_column_bytes=max(p['producer_column_cache_bytes'] for o in r['operators'] for p in o['panels']),metadata_widths=dict(sorted(meta.items())),observed_widths=dict(sorted(observed.items())),fixed_i16_bits_over_group_panel_visits=fixed,hypothetical_payload_bits_over_group_panel_visits=packed,hypothetical_width_meta_bits_over_group_panel_visits=width_meta,hypothetical_ratio=(packed+width_meta)/fixed,zero_column_contexts=zero_contexts),indent=2))
