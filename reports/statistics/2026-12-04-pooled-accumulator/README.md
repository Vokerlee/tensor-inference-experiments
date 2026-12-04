# Bounded exception-tier accumulator replay

All 144 cases completed: 48 original/nonbinary stress cases, each with zero,
two or four fast exception slots. All 184,320 prefix slabs pass the independent
set-based allocation/placement audit, and every FP32 prefix matches the earlier
[exact-state reference](../2026-12-04-quad-accumulator/README.md).
Original partial inputs reuse [the existing parent](../2026-12-04-integer-partial-codec/README.md).
Source: `d14265692a9d494d1a6d73efc3f63f1a3f91bb32`.

Each slab has three fixed base words; raw mode places only its fourth word in
an exception slot. Fast and secondary slots together cover all slabs, so an
all-raw workload remains exact. Both memory tiers, control records, a proposed
free-index stack and one codec staging slab are inventoried. This redistributes
capacity and does not compress the worst-case global data reservation.

Arrays retain all tier reads/writes, locations and allocator histories, final
base/pool words and descriptors, free slots and final FP32 values. Reports retain
every prefix hash and source/reference SHA256. Unused pool bytes can be stale.

```sh
.venv/bin/python scripts/probe_pooled_accumulator.py \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --reference reports/statistics/2026-12-04-quad-accumulator/quad-accumulator-20261204 \
    --output results/reproduced-pooled-accumulator
```

This is four-row operator evidence, not a full-network output trace or
quantization-quality test. Physical allocator, metadata-cache, port, latency
and energy costs are not measured. No model or checkpoint was downloaded.
