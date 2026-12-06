# Same-precision raw source padding

[Index](index.json) retains the completed108-case sweep and independent audit.
[Evidence](evidence.json) binds six command/log/selection attachments. The capsule
is approximately78 KB, with no copied tensors, models or full event traces.

All72 old service results reproduce exactly;36 additional raw cases allocate
129physical words per128BF16 values. Independent port/token replay checks
57,732,480 logical deliveries and745,510 declared service phases. Padding holes
are never read as operands. Twenty-two combined tests pass. No neural inference,
target hardware clock or energy measurement is performed.

At public source `2859bd6d89b8e689ea2dfbdf2bd81875ee7c853c`, with preceding reports:

```sh
.venv/bin/python scripts/probe_padded_source_service.py --reference-service results/direct-source-service-20261206/report.json --output results/padded-source-service-20261206
.venv/bin/python scripts/audit_padded_source_service.py --source results/padded-source-service-20261206/report.json --output results/padded-source-service-audit-20261206
```

Use fresh destinations. Saved commands cap memory at1000 MB, no swap and two
CPU cores. The selection helper reads completed JSON only. See the
[report](../../2026-12-06-padded-source-service.md) for capacity and writer limits.
