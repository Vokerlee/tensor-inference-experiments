# Lookup/shift tail-power statistics on native LTX rows — 4 December 2026

The [integer statistic reference](../../../docs/bf16-integer-tail-statistics.md)
uses one uint16 per 32-value compact-source cell. Existing maximum headers
provide its power-of-two unit. Upward mantissa binning, a fixed square table,
directed shifts and additions replace the FP32 tail-square producer arithmetic.
The recipe is not a synthesized implementation or a new squaring claim.

All 288 sampled native calls are reused from the [source capsule](../2026-12-04-bf16-source-storage).
Five mantissa-bin variants cover 368,640 cells and 11,796,480 source values.
Independent exact-dyadic checks verify 1,843,200 cell bounds and 230,400 directed
eight-cell group combinations. The observed largest statistic is 52,256 units;
the all-finite-BF16 bound is 63,488. No floating-point domain flag is stored.

## Source-budget diagnostic

Each row below concerns linear INT8 source quantization at a 2% source-relative
error budget, covering 46,080 receiving groups. Integer alignment uses only
whole cells and directed exponent shifts.

| Mantissa fraction bits in square table | Accepts after integer alignment | Misses versus source reference |
|---|---:|---:|
| 0 | 36,459 | 782 |
| 1 | 36,926 | 315 |
| 2 | 37,115 | 126 |
| 3 | 37,193 | 48 |
| 7 | 37,241 | 0 |

The original-source FP64 reference accepts 37,241 groups. The earlier
[header/count bound](../2026-12-04-bf16-tail-power) accepts 32,436. Thus the
three-bit table recovers 4,757 of 4,805 decisions lost by that cheaper bound
(99.001%). At a 1% budget it still misses 16 of 10,121 reference choices;
the seven-bit table misses three. Matching the 2% row does not imply matching
every policy. Full per-call/variant/format/width/budget counts are archived.

Directed grouping also has a measurable effect: for the three-bit table at
2%, summing decoded cell bounds accepts 37,194, whereas integer alignment
accepts 37,193. The screen checks 12,441,600 policy/group coordinates across
five variants. No bound underestimated its exact tail in the audits, and no
screen accepted above its FP64 reference budget.

**The remaining source-budget calculation is an FP64 diagnostic**, not a fully
directed hardware controller. It uses real `s*q` reconstruction, without a BF16
store boundary. It does not certify receiving output error, complete-model
quality or stochastic/fractional observers. No model or extra matrix product
is run. Producer readiness, lookup ports, buffering, alignment and reductions
are not free.

Compact codes, maxima and a single uint16 statistic occupy 17,694,720 bytes,
versus 23,592,960 BF16 bytes: **25% smaller logical array payload**. All variants
have the same statistic size. The capsule retains all five as research evidence;
deploying five statistics simultaneously is not assumed. No bank padding,
memory transaction, circuit latency or energy result is measured.

## Reproduce

Restore the parent source capsule first. Then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/probe_ltx_integer_tail_statistics.py \
    --evidence results/bf16-source-storage-restored/ltx-source-storage-20261204 \
    --output results/bf16-integer-tail-power-replayed
```

The report and 288 unit-array containers are retained with hashes. Original
source rows and headers come from the parent capsule and are not duplicated.
The CPU producer peaked at about 293 MiB RSS, with no swaps; its execution
time is not target hardware time. A unit-corruption control confirms that the
independent exact auditor rejects an underestimated cell.
