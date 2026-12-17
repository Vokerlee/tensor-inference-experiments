# Transfer to fixed-W8 GEMM and Wan temporal contrasts

This replay applies the [conditional normalization certificate](../2026-12-17-ltx-coordinate-repair)
to 48 learned fixed-weight GEMM rows and six paired Wan temporal
contrast rows per convolution lowering. The 120 cases cover 4-bit
and 8-bit activation encoding. The receiving RMSNorm here is
diagnostic. Each reference and finite output shares a positive
candidate-derived lattice rescaling. The underlying contractions
use saved activations and fixed decoded coefficients.

The comparison below uses an initial radius 1.25 times the true
preactivation error norm, then reveals the listed subset of
reference coordinates. Cells give certified and realized counts
after unit repair. The no-probe case retains the original output.
The complete N128 case reveals the whole reference for these
128-output cuts.

| Route and width | Relative tolerance | No probe | First 32 repaired | First 64 repaired | Full N128 repaired |
|---|---:|---:|---:|---:|---:|
| GEMM A4/W8 | 1/8 | 36 / 47 | 46 / 47 | 46 / 48 | 48 / 48 |
| GEMM A4/W8 | 1/16 | 0 / 1 | 0 / 13 | 1 / 34 | 48 / 48 |
| Wan im2col A4/W8 | 1/8 | 0 / 0 | 0 / 0 | 0 / 0 | 6 / 6 |
| Wan Winograd A4/W8 | 1/8 | 0 / 0 | 0 / 0 | 0 / 0 | 6 / 6 |
| Wan im2col A8/W8 | 1/16 | 1 / 2 | 2 / 3 | 2 / 4 | 6 / 6 |
| Wan Winograd A8/W8 | 1/16 | 4 / 4 | 4 / 6 | 4 / 6 | 6 / 6 |

The gain choice certifies 39 instead of 38 fixed-W8 A4 GEMM rows
after four probes at 1/8, versus 36 before acquisition. That
difference is one case under the oracle radius and diagnostic
receiver. The gap from 1 certified to 34 realized in the 64-probe
A4 GEMM case shows that modifying an output and certifying it are
separate. On the A4 Wan cases, even repairing half the values
cannot pass the tested 1/8 tolerance in these captures. Dense
exact recovery affects the whole panel and needs the corresponding
computation or storage source.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50060199549)
checks all 120 fixed-weight cases. The [index](index.json) binds
the immutable inputs, both runs and the matching old probe
outcomes. These checks do not measure finite hardware receiver
rounding, wall-clock device time or energy.
