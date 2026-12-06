# Context-compatible source request inventories

[Index](index.json) contains the completed 72-case source-order sweep and its
independent audit. [Evidence](evidence.json) binds six attachments: both commands/
logs and the presentation-selection script/data. The capsule is about 42 KB;
no weights, model downloads, source tensors or full request traces are copied.

All 49,896 requests and 34,729,344 word deliveries are independently reconstructed
from Winograd matrix support. Timestamp-heap replacement checks the candidate's
associative LRU. These are geometry-only source inventories, not new neural
arithmetic, banked-cache implementations, physical cycles or energy measurements.

With the hash-bound preceding geometry report present, public source
`4d11f4862722042a5c389bf3fe0f8c22c9356af8` reproduces both reports:

```sh
.venv/bin/python scripts/probe_context_source_replay.py --geometry-source results/finite-window-feeder-v2-20261205/report.json --output results/context-source-orders-20261206
.venv/bin/python scripts/audit_context_source_replay.py --source results/context-source-orders-20261206/report.json --output results/context-source-orders-audit-20261206
```

Use fresh destinations. Saved commands cap memory at 1000 MB, no swap, two CPU
cores and offline model access. The presentation helper reads completed JSON
only; it does not generate experiment evidence. Thirteen focused tests pass,
including independent rejection of changed counts. See the
[report and scope boundaries](../../2026-12-06-context-source-orders.md).
