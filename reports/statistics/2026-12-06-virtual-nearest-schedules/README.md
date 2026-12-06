# Unexpanded nearest2 sources: a stronger same-precision control

[Index](index.json) preserves720 complete profiles/2367 frontier points and an
independent audit of8,104,104 chronological weight references.
[Evidence](evidence.json) binds six command/log/selection attachments. No model,
source tensor, checkpoint or complete output is copied.

At clean source `4d64c5f7b5b2f3e4a0db527e3c4a4b2ce84c5c7b`, restore the earlier
[supported study](../2026-12-06-supported-winograd-schedules/README.md) and its
linked inputs at their original logical paths, then use fresh destinations:

```sh
.venv/bin/python scripts/probe_virtual_nearest_schedules.py --source results/supported-winograd-schedules-20261206/report.json --audit results/supported-winograd-schedules-audit-20261206/report.json --output results/virtual-nearest-schedules-20261206
.venv/bin/python scripts/audit_virtual_nearest_schedules.py --source results/virtual-nearest-schedules-20261206/report.json --output results/virtual-nearest-schedules-audit-20261206
.venv/bin/python results/virtual-nearest-schedules-20261206/selected-comparisons.py --expanded results/supported-winograd-schedules-20261206/report.json --virtual results/virtual-nearest-schedules-20261206/report.json --output /tmp/virtual-comparisons.json
```

Recorded commands limit memory to1000M, disable swap, allow two CPU cores and
keep model access offline. Seventy-three affected tests pass, including source/
exponent/transform equivalence at boundaries and constrained physical arenas.

The independent auditor enumerates unique pre-resize addresses and checks actual
2MiB ARG/RES reservations. An expanded-source shadow increases ONLY its audit
budget by the independently reconstructed source difference, allowing earlier
independent oracles to check unchanged rules. That enlarged shadow budget is
not claimed physical memory. The virtual candidate generator is never imported.

All120 matched raw/producer streaming policy pairs have equal minimum programming
counts. This comparison concerns five nearest2 operators and the declared policy
family; ordinary convolutions, physical service/energy and new network quality
remain outside it. All16 inverse retirements and existing frontend action costs
remain paid; address mapping, writer routing and bank throughput are conditional.
