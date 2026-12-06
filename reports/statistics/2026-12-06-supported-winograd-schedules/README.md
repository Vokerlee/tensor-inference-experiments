# Supported Winograd schedules in shared argument/result arenas

[Index](index.json) contains two complete reports: 2016 profiles/13,932 frontier
points and an independent audit of every point with70,501,968 chronological
weight references. [Evidence](evidence.json) binds seven attachments: commands,
logs, selected rows, their original derivation script and a portable selector.
About5.1MiB preserves metadata only; no model or source/output tensor is copied.

Nine contracts distinguish support as well as geometry for24 captured operators.
The archived recognizer/mask and frozen raw/producer fingerprints establish the
known9/16 support in five nearest-upsample convolutions. This extends an existing
baseline, not a new sparsity finding. Both representations receive the same mask.

At clean source `bc271db0f068b4d51ca9f2ad6a927d8195da4b9f`, with referenced old
reports restored at their original logical paths:

```sh
.venv/bin/python scripts/probe_supported_winograd_schedules.py --raw-schedules results/joint-raw-schedules-20261206/report.json --support-report reports/statistics/2026-11-24-winograd-support-model/winograd-support-decoder-discovery-20261124/report.json.gz --column-proof results/producer-column-full48-20261206/report.json --output results/supported-winograd-schedules-20261206
.venv/bin/python scripts/audit_supported_winograd_schedules.py --source results/supported-winograd-schedules-20261206/report.json --output results/supported-winograd-schedules-audit-20261206
.venv/bin/python results/supported-winograd-schedules-20261206/select-frontiers.py --source results/supported-winograd-schedules-20261206/report.json --output /tmp/selected-supported-frontiers.json
```

Use fresh numerical destinations. Recorded commands cap each job at1000M memory,
zero swap and200% CPU; model access is offline. The portable selector was checked
against every saved selected field. The original derivation script assumes its
private research-directory location; use `select-frontiers.py` after restoration.

The auditor independently reconstructs live layouts, support changes, work and
weight replay. Earlier independent dense oracles check unchanged rules through
an explicitly restored dense shadow. It imports neither the candidate enumerator
nor its capacity/cache-miss formulas. Binding archived inputs is shared parsing.
Audit covers reported points, not completeness over all possible schedules.

Eager and conditional dead-coordinate frontend variants remain distinct. All16
FP32 retirements and inverse operations are paid. Raw I8/producer I16 retained
accesses, padded LHS, weights/scales and shared arena capacity remain explicit.
No physical energy, target cycles, new numerical zero-elision execution or new
complete-network quality result follows from these metadata inventories.
