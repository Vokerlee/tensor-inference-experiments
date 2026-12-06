# Explicit direct-cache source service

[Index](index.json) preserves the completed 72-case service sweep and independent
port/token audit. [Evidence](evidence.json) binds six attachments: both commands/
logs and the presentation-selection script/data. The approximately 51 KB capsule
has no copied tensors, models or full event traces.

The independent state machines check 34,729,344 delivered source-word identities
and 455,906 declared service phases. The hash binds per-bank hit/miss sequences;
probe/fetch/fill events are deterministically regenerated. This proves the
stated source-only protocol under its assumptions, not target SRAM timings,
whole-pipeline throughput, controller implementation, energy or neural quality.

At public source `54aa8aa32ea8f123b67aab3e093496c77307539f`, with the bound parent
inventory present:

```sh
.venv/bin/python scripts/probe_direct_source_service.py --source results/context-source-orders-20261206/report.json --output results/direct-source-service-20261206
.venv/bin/python scripts/audit_direct_source_service.py --source results/direct-source-service-20261206/report.json --output results/direct-source-service-audit-20261206
```

Use fresh destinations. Saved commands cap memory at 1000 MB, no swap and two
CPU cores. Nineteen combined source/service tests pass. Source is already
resident; no ingress or transform/receiving service is inferred. See the
[interpretation and negative control](../../2026-12-06-direct-source-service.md).
