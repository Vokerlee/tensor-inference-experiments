import json, runpy, sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
def profile(phase):
    print(json.dumps(dict(phase=phase, status=[s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith(('VmRSS:', 'VmHWM:'))], memory_max=(cg/'memory.max').read_text().strip(), memory_peak=(cg/'memory.peak').read_text().strip(), events=(cg/'memory.events').read_text())),flush=True)
sys.argv=sys.argv[1:]
profile('before')
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
finally:
    profile('after')
