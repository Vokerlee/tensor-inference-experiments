# Sharing transformed coordinates between differently quantized windows

Can overlapping spatial windows choose their own activation step while
retaining exact equality to the specified **direct** integer convolution?
The [earlier exponent comparison](../2026-12-17-conv-scale-window/README.md)
quantized prepared coordinates. Here all activation rounding occurs before
the transform, separately for each receiving window. The output contract
is stronger and distinct. The data are the same [32 groups](../2026-12-17-conv-relative-sign-ranges/README.md)
from five LTX and SANA archives, with the original synthetic signed filters.

## Prediction and implementation

Each group contains 256 channels of a 4 by 4 spatial tile. Four 3 by 3
windows each choose the smallest dyadic step covering their magnitude
maximum across all taps and channels with symmetric signed b-bit codes,
b in {4,8}. Use the BF16 lattice as the finest allowed step and round ties
to even. Use one unchanged step per output window in the reference.

For each of 16 coordinates collect the exponents of the windows covering
it. Keep one product per distinct exponent whose difference from the
minimum there is less than b. Larger differences force rounded zero at
that position and throughout the corresponding transform support.
One matrix issue below denotes one 256-element dot per active output
channel, with four synthetic lanes. It is not a measured cycle.

The [implementation](../../../scripts/window_code_transform.py) uses the
standard F(2,3) activation and inverse matrices. Double the filter matrix
in each direction, so the final division by four is exact. Each live
coordinate reuses its filter panel across its labels. Route its signed
contribution only to matching outputs. Generate horizontal-first and
vertical-first input transforms with memoized sums. Retain the cheaper
addition count. A second 8-bit issue supplies the high digit when a
transformed activation lies outside [−128,127]. The exact decomposition
is low + 128 high with low in [−64,63]. Transformed weights fit signed
eight bits for these filters. Other weights can need extra work.

## Independent tests

The [checker](../../../scripts/check_window_code_transform.py) uses a
direct integer convolution. For each of 1250 grids (two widths and every
four-tuple of shifts from 2, 3, 5, 6, 10), a private corner anchors each
maximum. Changing one source entry at a time leaves the labels fixed.
The differences of direct coefficients for nine basis filters give a
rank lower bound by elimination modulo 257. It equaled the predicted
product count in every case. The assembled signed inputs agreed for
all nine filters. Both transform orders agreed. These are arithmetic
checks on conditional input domains, without a network or quality claim.

## Captured sources

Each of the 64 direct and transformed comparisons matched exactly in all
four windows and four filter outputs. All source hashes and zero low
halves of the BF16 values are checked. The dense direct route costs
1152 vector issues per width. The direct zero-skip control removes
all-zero input vectors for free. Full grids use 16 products per distinct
exponent, with wide operands. The masked schedule uses the same fixed
filter grid. The last row of issue counts charges narrow input replay.

| Quantity over 32 groups | INT4 activations | INT8 activations |
|---|---:|---:|
| Groups with different window steps | 4 | 1 |
| Direct issues with zero skipping | 1007 | 1007 |
| Full grids at observed steps | 576 | 528 |
| Live products with wide operands | 544 | 520 |
| Issues on an 8-bit path | 544 | 587 |
| Groups above direct zero-skip issue count | 0 | 1 |
| Input transform adds per channel, summed over groups | 1088 | 1040 |
| Groups changed by one common tile step | 4 | 1 |
| Smaller squared error with local steps | 3 | 0 |
| Relative error of local steps against wide direct | 54.3454% | 3.22690% |
| Relative error of common step against wide direct | 55.6080% | 3.22690% |

The relative error is the square root of the total squared output
difference divided by total squared reference output, computed before
rounding the printed values. The large INT4 error and the absence of an
INT8 quality advantage on this sample rule out using these numbers to
recommend a precision. One common scale changes some exact outputs.
A deployment permitting that change should also compare one full grid
per tile. The strongest arithmetic improvement here comes from the
ordinary transform. Removing unused coordinates saves only 32 and 8
wide products beyond complete grids. INT8 operand replay costs 67
extra issues. Avoid inferring the value of a custom controller from
a comparison with dense im2col alone.

The work counts omit scale reduction, address generation, inverse
fan-out service, replay control, cast costs, data movement and weight
reprogramming. A compiler can generate the same masks. The 256 channels
are an existing test grouping. A four-filter synthetic receiver cannot
show utilization of a 128-output array, network quality or hardware
speed. The structural rank statement applies to arbitrary filters on a
fixed label class. Further observation of data zeros, fixed weights and
re-encoding can change the comparison.

## Reproduce

Use the [recorded revision](https://github.com/Vokerlee/tensor-inference-experiments/commit/fa3d20fe061ae8a78992d55d3ed8e59b4a07e09c),
the [frozen inputs](../../../data/conv-budgeted-issues-20261216/protocol.json)
and the [CPU workflow](../../../.github/workflows/window-code-transform.yml).
Standard library only.

    python3 -B scripts/check_window_code_transform.py --output result.json

[Complete rows and rank counts](result.json) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51487908590)
