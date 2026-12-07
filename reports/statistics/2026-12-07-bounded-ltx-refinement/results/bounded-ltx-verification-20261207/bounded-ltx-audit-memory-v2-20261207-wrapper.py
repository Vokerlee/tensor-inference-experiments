import json,resource,runpy,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
print(json.dumps(dict(phase='before',rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,memory_max=(cg/'memory.max').read_text().strip())),flush=True)
sys.argv=['scripts/audit_bounded_ltx_refinement.py','--source','results/bounded-ltx-affine9-full12-20261207/report.json','--output','results/bounded-ltx-affine9-independent-memory-audit-v2-20261207']
runpy.run_path(sys.argv[0],run_name='__main__')
print(json.dumps(dict(phase='after',rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status=[s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith(('VmRSS:','VmHWM:'))],memory_peak=(cg/'memory.peak').read_text().strip(),events=(cg/'memory.events').read_text())),flush=True)
