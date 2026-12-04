# Integer tail-power reference

This statistic supplements the [quantizer-compatible source](bf16-quantizer-storage.md).
The source's discarded coordinates quantize to integer zero for its permitted
later RNE queries. Their squared norm is the missing term when estimating source
quantization error from the compact reconstruction. It is not the receiving
matrix's output error, error direction, or a stochastic-rounding probability.

The numerical producer in `scripts/bf16_integer_tail_statistics.py` performs
integer field extraction, upward mantissa binning, a static square-table lookup,
directed right shifts and unsigned additions. It does not execute floating-point
multiplications or any matrix multiplication. This reference does not synthesize
the circuit, establish throughput or claim a novel squaring technique.

## Representation and bounded arithmetic

For a 32-value cell, let `e` be the exponent field of the existing positive BF16
maximum header. Set `e_ref = max(e, 1)` and `p = 2^(e_ref - 127)`. The largest
discardable magnitude is at most `p/128`. This holds also across the subnormal
transition; tests enumerate every finite BF16 header.

Choose a retained fraction count `t` from 0 to 7. A normal magnitude has integer
significand `m = 128 + fraction`; a subnormal has `m = fraction`, with effective
exponent field 1. Round `m` upward to a multiple of `2^(7-t)`. Its corresponding
upper magnitude remains at most `p/128` on discarded coordinates. A square
lookup and a directed shift produce `ceil((upper_magnitude/p)² * 2^25)` units.
Zeros contribute zero. Each contribution is at most 2048.

At least one value attains a positive cell maximum and is retained, so there
are at most 31 nonzero tail contributions. Their sum is at most 63,488 and fits
**one uint16 word per cell**. The all-zero cell yields zero. The exponent comes
from the existing source header, so no additional exponent or validity byte is
stored. All finite BF16 cells are supported by this integer recipe, including
cases where an FP32 squared norm would overflow or underflow.

For `t=3`, the reference table contains 17 unsigned squares of at most 17 bits:
289 logical table bits, held in 68 NumPy bytes. Actual circuit area, replication,
ports and clock rate are unpriced. The `t=0` table has three fixed entries and
permits a simpler hardwired implementation, at the cost of a looser bound.

For eight whole cells, take the maximum reference exponent. Ceil-right-shift
each cell's units by twice its exponent difference and add. The result is at
most 507,904, fitting 19 bits; the implementation returns uint32. This directed
alignment can lose decisions. It does not support cell fragments for free.

Binary64 decoding in the auditor is exact for these integer/exponent domains.
A future FP32 controller still needs a specified conversion and budget-comparison
contract. Producer cell-range readiness, buffering, zero selection, table reads,
shifts, accumulation, stored statistics and consumer reads all require cost.

## Observed tradeoff

The [native-row capsule](../reports/statistics/2026-12-04-bf16-integer-tail-power)
checks 288 sampled LTX calls without a model run. It records both per-cell and
integer-aligned bounds with independent exact-dyadic audits, and compares them
using explicitly diagnostic FP64 source-error screens. No complete-model
quality, physical memory traffic or hardware energy result is established.

Compact source codes, exact maximum and this statistic total 48 bytes per 32
values, versus 64 BF16 bytes. That 25% reduction is logical field payload;
bank layout, burst padding, metadata routing and decode work remain unmodeled.
The statistic does not enable raw BF16 fallback or transforms before quantization.
