# Stored-state precision on twelve frozen LTX projections

[index.json](index.json) preserves four complete statistical payloads: the
producer replay, independent storage audit, conditional capacity ledger and
verification summary. [evidence.json](evidence.json) binds 49 executed script
snapshots, ten test files, the passing 53-test log and guarded-run resources.
There are no new tensor or checkpoint copies. Hardlinked inputs are immutable.

Producer source: `6f9eaf196a00439216caab8a7cf55f19f8a493de`.
Independent audit: `5bb1661d0aecc8760ce3db6e3cd319460974ceaf`.
Capacity ledger: `c91f8f04a68c533b80ce057e777f3073beded296`.
All four policies consume the same already-computed weighted FP32 products.
Only nonterminal states are encoded. Full original call dictionaries remain
exact against the [FP32 retirement control](../2026-12-07-fp32-retirement/README.md).

Restore the pinned parent data and use fresh output directories:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/header-endpoint-cohorts-20261207/report.json \
    --retirement fp32 --partial-storage \
    --compare results/bounded-ltx-fp32-retirement-20261207/report.json \
    --output results/fresh-partial-storage
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_bounded_ltx_endpoint.py \
    --source results/fresh-partial-storage/report.json \
    --output results/fresh-partial-storage-audit
.venv/bin/python scripts/partial_capacity_ledger.py \
    --source results/bounded-ltx-affine9-full12-20261207/report.json \
    --output results/fresh-partial-capacity
```

The independent audit checks 786,432 storage-policy output words, 44,928
prefix-factor records and 15,360 exact FP32 prefixes, alongside the original
196,608 outputs and 7,864,320 integer words/chains/work. All modes fit these
sampled finite ranges; overflow is explicitly unsupported, without free raw
fallback. Producers/audits run with 200MiB memory, no swap, one CPU and a live
2.5GiB host-space guard; observed VmHWM is 137,340/107,832KiB, with zero OOM.

Four sampled rows per call do not establish full-network quality, native M256
utilization or task accuracy. Capacity scenarios use full captured dimensions
but declared queues/alignment/reservations, not measured banks, ports, cycles,
area, physical SRAM transactions or energy. See the
[interpretation](../../2026-12-07-partial-state-storage.md) for balanced quality
results, competing schedules and prior-art limits.
