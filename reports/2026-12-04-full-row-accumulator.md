# Full real-row state coverage changes the practical comparison

Every row of one ConvNeXtV2-Tiny receiver panel is now checked, extending the
earlier four-row LTX controls. The captured layer is
`stages.1.blocks.0.mlp.fc2`: input `(1,96,96,768)`, full output
`(1,96,96,192)`. The first 128 output columns are all valid, giving
M9216/K768/N128. The remaining 64 columns are excluded.

One existing 160px image is resized to a configured 768px input. No new image
or checkpoint is downloaded. Native FP32 CPU execution with and without the
read-only hook produces identical complete network output bytes. This is not
a high-resolution accuracy benchmark or a quantized network trajectory.

## Numerical contract and independent audit

The reference uses live symmetric INT8/POT activation grids per row/K256 group
and prepared weight grids per K256/N128 panel. Integer dots have magnitude at
most `256*127²`, so their values fit exact FP32 integer representation. FP64
BLAS is the offline dot oracle; scaled partials accumulate in ascending K order
as FP32. Final bias application is shared across all controls.

Each contiguous four-row cohort passes through the existing exact storage
oracle. All 4,608 nonterminal cohorts select INT24, with no raw exception in
this panel. Every stored/reloaded prefix and final output matches the declared
reference bytes. An independent auditor imports neither its quantizer nor the
codec: INT64 dots, separate rounding/grid checks and output replay validate
3,538,944 partial values and 6,912 prefix cohorts.

This establishes actual full-row numerical coverage for this panel. It does
not extrapolate LTX exceptions, establish coverage on other inputs, or place
all 9,216 rows simultaneously in a 2 MiB result buffer.

## Stronger ordinary-state controls

FP16/BF16 controls round only nonterminal stored state, loading it back before
the next unchanged FP32 addition. Final output and bias remain matched FP32.

| State | Logical feedback bytes | Additional RMS error versus the quantized reference |
|---|---:|---:|
| Raw FP32 | 18,874,368 | 0 |
| Exact INT24 plus coalesced 16-byte control | 14,303,232 | 0 |
| FP16 | 9,437,184 | 0.00004726 |
| BF16 | 9,437,184 | 0.00039618 |

Exact storage reduces this logical feedback inventory by 24.21875%. Ordinary
16-bit state halves it. The reference itself has RMS discrepancy 0.00879150
from the native panel output, including quantization and changed arithmetic
boundaries. FP16 adds about 0.54% of that discrepancy's RMS magnitude. This
does not prove unchanged task accuracy, but makes FP16 a necessary practical
baseline before preferring a custom exact codec.

The saved error cross term also matters. FP16's additional squared error is
0.00263484 while its cross product with the reference discrepancy is
−0.00113340; cancellation makes the final native-reference change smaller.
It is not correct to infer exact arithmetic from similar aggregate errors.

## Capacity and dataflow interpretation

A raw N128 FP32 row consumes 512 bytes, so 2 MiB holds 4,096 rows before other
state. The previously defined pooled layout holds 5,280 rows with its charged
fast exception/control reservation and separately reserved secondary tier.
Ordinary 16-bit data would hold 8,192 rows before controls/workspace. For this
M, both narrower alternatives can cross the same nominal three-to-two row-tile
boundary; exactness alone does not provide an exclusive capacity advantage.

All three INT8 RHS groups total 96 KiB and can fit the declared 2 MiB argument
budget with bounded LHS staging. Backing retention therefore differs from
programming a single internal RHS context. A smaller tile count does not imply
the same reduction in backing fetches. Dedicated near-core accumulation is
another comparator, with its own access and repeated-programming costs.

These are numerical and logical inventories. Coalesced control access, cache
footprint, codec staging, bank ports, actual stationarity and encoder/decoder
energy remain unpriced. FP16 overflow/quality behavior on other networks also
remains unproved. The evidence supports further comparison; it does not select
exact storage as a new energy-efficient inference algorithm.

[Complete native data, products, audit and reproduction](statistics/2026-12-04-full-row-accumulator/README.md).
