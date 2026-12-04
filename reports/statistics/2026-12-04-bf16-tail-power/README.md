# Tail-power summaries for later source quantization — 4 December 2026

For the [eleven-bit quantizer-only source](../2026-12-04-bf16-source-storage),
discarded coordinates always produce integer zero under its permitted later
RNE queries. Let the original source be `x`, its compact reconstruction `y`,
and the reconstructed integer-quantized input `z = s*q`. The discarded source
and retained quantization error have disjoint support, hence
`||x-z||² = ||y-z||² + E_tail`, where `E_tail` is the sum of discarded squares.
This elementary identity concerns the source norm, not receiving/output error.

Two upper bounds are compared on the same 288 native LTX calls:

- A stored FP32 tail-power upper bound and one validity byte per 32-value cell.
  Normal BF16 squares are exact FP32; a conservative summation coefficient and
  upward correction enclose the sum. Unsupported squares/overflow invalidate it.
- A bound from the exact cell maximum and number of reconstructed zeros:
  `zero_count * largest_discardable_magnitude²`. It needs no stored power
  scalar but still requires counting and bound arithmetic.

An independent exact-dyadic audit checks every bound on all 368,640 cells.
Both bounds are valid on this corpus; 205,141 cells have nonzero discarded
power. Tests separately cover every finite BF16 maximum and explicit
underflow/overflow/empty-tail behavior. Invalid bounds must decline optimization
or use a separately preserved fallback; zero with `valid=False` is not a bound.

## Numerical source-error screen

The diagnostic compares the norm of source quantization error with a fraction
of the original source norm, for K256 groups. **Only the tail enclosure is
certified using exact arithmetic.** The surrounding screen uses FP64 reductions;
it is not a complete directed hardware controller or final network guarantee.
Reconstruction here is the real product `s*q`, without a BF16 store boundary.

| Source policy | Relative budget | Reference accepts | Stored power | Header/count |
|---|---:|---:|---:|---:|
| Linear INT8 | 1% | 10,121 | 10,121 | 9,578 |
| Linear INT8 | 2% | 37,241 | 37,241 | 32,436 |
| Dyadic3 INT8 | 2% | 35,091 | 35,091 | 30,372 |
| POT INT8 | 2% | 21,761 | 21,761 | 18,975 |
| Linear INT6 | 5% | 18,240 | 18,240 | 17,549 |

Each row covers 46,080 receiving source groups. Across all 54 declared
format/width/tolerance policies, the stored-power screen has the same decisions
as the FP64 original-source reference. This observed equality is not a proof
that the complete screen always agrees. The header bound can lose decisions;
whether recovering them is worthwhile depends on source lifetime and cost.

The original BF16 payload is 23,592,960 bytes. Compact codes plus maxima occupy
16,957,440 bytes. Adding actual FP32 power arrays and byte-validity arrays raises
the required data to 18,800,640 bytes, a 20.3125% reduction from BF16. A hypothetical
packed validity bit would give 18,478,080 bytes, or 21.6797% reduction; that flag
packing is not implemented. Debug/reference arrays in this capsule are evidence,
not required deployment fields. No bank padding or metadata access cost is priced.

The producer needs current cell-range readiness, tail selection, squares and
reduction. Its work is not free, even though no extra matrix product is used.
It does not recover fractional-observer directions, stochastic probabilities,
raw BF16 fallback or transforms before quantization. No complete-model quality,
target latency or physical energy advantage is measured.

## Reproduce

Restore the parent source capsule first. Then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/probe_ltx_tail_statistics.py \
    --evidence results/bf16-source-storage-restored/ltx-source-storage-20261204 \
    --output results/bf16-tail-power-replayed
```

The capsule retains the full report and 288 per-call power/validity/reference
arrays. Native source rows are supplied by the existing parent capsule rather
than duplicated here. Every source identity and array-container hash is checked.
The original run peaked at about 99 MiB RSS, with no swaps; its CPU execution
time is not target hardware time. Implementation and domain details are in
`scripts/bf16_tail_statistics.py`; independent exact power arithmetic comes from
`scripts/rms_norm_audit.py`.
