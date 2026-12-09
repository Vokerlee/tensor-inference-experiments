# Complete residue-range screen

`evidence.zip` preserves both 76-group native screens, their 152 NPZ containers,
complete reports, test/pilot resource logs, both numerical summaries and the
scaled-output basis check. No losing group, panel or prefix was removed. Original
captures and checkpoint tensors are referenced by hashes instead of copied.

`manifest.json` pins publicly reachable execution revisions. The final source
adds stronger controls and bank masks; all previously recorded arrays remain
equal. Requirements are the existing pinned experiment environment.

```sh
.venv/bin/python -m pytest -q tests/test_residue_winograd_range.py
.venv/bin/python reports/statistics/2026-12-09-residue-winograd-range/audit.py
.venv/bin/python scripts/probe_residue_winograd_range.py --output /tmp/residue-screen
```

The last command needs the hash-bound parent inputs and checkpoint already
present locally; it performs no download and does not generate a new network
trajectory. Use the local bounded runner on a constrained WSL system.

The independent audit imports no producer transform or selector. It verifies
container hashes, interval arithmetic, prefix and panel decisions, activity
masks, bank/argument/return counts, all integer witnesses and unchanged arrays
between versions. It does not reload and revalidate original model tensors,
recompute every receiving output, or certify an accelerator energy result.
