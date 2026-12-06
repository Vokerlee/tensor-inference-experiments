# A raw coordinate can be quantized and emitted without an M-row code cache

The direct-rematerialized raw BF16 control now has a row-streaming arithmetic
reference. For a fixed K group and Winograd coordinate, each spatial row is
computed, range-reduced, encoded and offered to the matrix input before the next
row reuses the buffer. This is a known recomputation/storage control, not a new
transform or quantizer. It strengthens the raw baseline for our representation.

## Exact producer contract

Two K-element FP32 vectors hold the two horizontal source pairs. Their signed
combination forms one transformed coordinate, whose current absmax selects the
same containing FP32 INT8 step as the earlier direct control. A single K-element
INT8 buffer is reused. Each read-only view must be consumed before advancing;
a physical implementation requires a handshake or a separately charged queue.
The offline domain validator observes no values used to choose future rows.

At live K256, producer scratch is2048B, the code vector256B and the current
scale4B. This bound is independent of M, the number of spatial rows. It excludes
caller-owned BF16 source and downstream lifetimes. In particular, scale metadata
must survive until the associated result returns; conservatively charge4*M
bytes for the current coordinate. New contexts may require more if overlapped.
The current prepared weight scales and result collector remain additional.

Rematerialization costs48 rather than32 scalar transform additions per window
and channel, and reads64 rather than32 original source values in the declared
unshared add graph. These are logical operations, not SRAM transaction or clock
counts. Keeping weights fixed while streaming all M rows avoids per-row context
switching, but does not establish a frontend able to match the array's rate.

## Complete matched check

All48 old SANA decoder operator cases pass:17891328 final INT8 codes and their
FP32 steps match the already independently audited direct-rematerialized baseline.
There are1216 coordinate blocks across304 K-group/column combinations. The
legacy JSON field `columns` counts those1216 check records in streaming mode;
the per-record coordinate/column tags disambiguate them.

No new receiving products or neural outputs are measured. Equal codes/steps
hand off to the old verified products. Golden arrays are offline validation,
not proposed buffers. Eighteen directed tests cover streaming and column-cache
controls, K tails, signed zero, reciprocal behavior and source immutability.

The [complete evidence](statistics/2026-12-06-raw-coordinate-stream/README.md)
retains all row-stream fingerprints/counters and successful bounded process state.
Maximum host RSS762004KiB includes captured tensors, golden arrays and weights;
it is not the deployed producer footprint.

## Use in the next memory comparison

Allow raw source retained across output panels or loaded as K256 stripes. Combine
the row producer with the verified six-plane receiver and the charged source-scale
FIFO. Compare it with the lower-add four-coordinate cache, producer-coded source
and materialized transformed INT8. More repeated transforms or source reads may
outweigh saved storage. Weight backing fetches and array programming must remain
separate, with retained-weight controls before an energy conclusion.

At clean public source fc36c132 with the old hash-bound inputs available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_raw_winograd_column_cache.py --source results/raw-winograd-frontends-20261206/report.json --output results/raw-coordinate-stream-20261206 --preparation coordinate-stream
```

Use a fresh destination and recorded limits. This proves an arithmetic/control
interface and finite producer state, not current ISA support or physical banking.
