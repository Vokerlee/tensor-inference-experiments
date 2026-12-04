# Accumulator metadata cache evidence

All 240 scenarios completed, verifying the actual preceding control bytes and
independent closed-form transfer counts. Eight content-deduplicated arrays
retain every backing-line read and dirty writeback, with logical access ordinal.
Source: `9a1c1710ccc38a2a43fa6e719dd20d1000ecacdc`.

The input is [the prior exact-state capsule](../2026-12-04-quad-accumulator/README.md).
Each original case has 32 16-byte control records. Scenarios compare one
resident 512-byte line, flushing on owner switch, and an eightfold repeated
working set with sequential/conflicting access or enough cache capacity.
Repetition is synthetic locality stress, not new measured neural-network rows.

```sh
.venv/bin/python scripts/probe_accumulator_metadata_cache.py \
    --evidence reports/statistics/2026-12-04-quad-accumulator/quad-accumulator-20261204 \
    --output results/reproduced-metadata-cache
```

Read allocation is charged even for an initial write. Dirty eviction and
flush transfer full lines. The last reduction only reads feedback metadata;
its terminal control state is dead, permitting final cache discard. That
assumption is invalid if a later consumer still needs those descriptors.
Cache data capacity is explicit; tag/LRU/valid/dirty logic, SRAM timing and
energy are not measured. No model or checkpoint was downloaded or executed.
