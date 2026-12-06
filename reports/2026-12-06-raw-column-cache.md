# A strong raw-source control needs only four FP32 scratch vectors

The raw BF16 input path does not need a full FP32 first-stage plane for every
spatial window. Transform each window locally, quantize its four coordinates
for one transformed column, and retain their INT8 codes and FP32 scales.
This known fused-transform/cache control must be included before attributing
finite-memory gains to our producer-side representation.

For M F2 windows and live K channels, K <= 256, the arithmetic helper allocates:

| State | Logical bytes |
|---|---:|
| Four FP32 scratch rows | 16 K |
| Four final INT8 coordinate rows per window | 4 M K |
| Four FP32 scales per window | 16 M |

At K256 the scratch is 4096 bytes. At M256 the combined scratch/cache is
270336 bytes. Source retention, weight buffers, scalar control, alignment,
bank mapping and result storage are additional. A smaller source cohort may
outperform the largest feasible one after image boundaries and context loads.

## Safe overwrite and range barrier

For one horizontal transform coordinate, compute four original-row vectors
s0, s1, s2, s3. Vertical coordinates are s0-s2, s1+s2, s2-s1 and s1-s3.
After forming the first coordinate in s0, the original s0 is never needed again.
Each subsequent coordinate can therefore reuse this row. The three other rows
remain intact until the last coordinate. Every coordinate is reduced for its
current absmax and encoded before the scratch row is reused.

This retains the horizontal-first FP32 arithmetic of the previous control;
it does not move quantization ahead of the transform or assume that those
operations commute. Division and reciprocal/multiply are distinct supported
encoder contracts. The full frozen check below covers division; small tests
also cover reciprocal halfway behavior.

## Complete frozen check

All 48 old SANA decoder operator cases and 304 transformed columns pass:
17891328 final INT8 codes and their scales match the previously independently
audited horizontal-first post8 baseline. The largest sampled code/scale cache
is 66560 bytes, plus 4096 vector scratch bytes. No extra output-quality
measurement is claimed: identical input codes/scales use the old verified
products and inverses.

The [evidence capsule](statistics/2026-12-06-raw-column-cache/README.md) retains
all hashes/counters and the successful clean-source bounded process record.
Nine directed helper tests cover K1/K7/K256/K257, source immutability, strided
views, zero values and reciprocal encoding. Golden materialized arrays and
scalar-streamed domain checks are offline validation, excluded from deployed
transform counters. The scalar Python oracle is not a performance kernel.

## Consequence for full schedules

Compare final code caches with full-stage retention and direct rematerialization.
N-outer scheduling can retain raw source once while recomputing its transform
for each output panel. Moving N inward can reuse the code cache, but increases
simultaneous output state or causes result spills. Both source and result arenas
must be checked; more cache reuse cannot be declared free. A joint source,
weights and result schedule remains the next test.

At public source 44736ce8 with the frozen source reports restored:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_raw_winograd_column_cache.py --source results/raw-winograd-frontends-20261206/report.json --output results/raw-column-cache-20261206
```

Use a fresh destination and recorded memory/CPU limits. Bank cycles, DMA and
energy cannot be inferred from these logical state counts or host execution.
