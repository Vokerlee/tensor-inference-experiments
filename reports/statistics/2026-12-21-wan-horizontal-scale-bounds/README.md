# Early scale intervals on archived Wan source windows

The [independent same-depth Wan replay](../2026-12-21-wan-same-depth-transfer/README.md)
supplies two archived clips at calls 60 and 94. Each call
has both temporal pairs, eight recorded positions and four
temporal input windows. Use these exact BF16 source
words and their archived spatial 3×3 taps. For each
source window, evaluate the nine spatial F(2,3) plane
inputs supported by the first 3×3 corner. This is a
new transform of existing source patches, not a native
decoder execution. It does not expose a fourth row
or column or any later spatial output.

Convert BF16 to its exact dyadic lattice and evaluate
the horizontal and vertical sums without intermediate
rounding. The reference exponent is the minimum
power-of-two step that encloses the exact plane maximum
in a symmetric byte code of magnitude at most 127,
with the BF16 lattice unit as the floor. Keep the
quantization group at 128 channels throughout. Compare
early absolute maxima or signed extrema of the two
horizontal vectors. The signed summaries may use
smaller channel cohorts, whose bounds are combined to
certify the **same 128-channel scale**, not to quantize
the cohorts separately. The signed one-channel
condition supplies exact individual values and is
included as a control, not a compact summary.

There are 4,608 plane-group observations in 512
source-group corners. Positions, channels and temporal
windows share source data, so these counts do not
represent independent trials.

| Summary | Exact scale certified, planes / 4,608 | Conservative exponent happens to be exact | All nine certified, corners / 512 | All nine certified with nonzero source / 480 |
|---|---:|---:|---:|---:|
| Absolute maximum, 128 | 1,012 | 2,462 | 92 | 60 |
| Signed extrema, 128 | 1,033 | 2,651 | 92 | 60 |
| Signed extrema, 32 | 1,154 | 2,893 | 92 | 60 |
| Signed extrema, 8 | 1,539 | 3,128 | 92 | 60 |
| Signed values, 1 | 4,608 | 4,608 | 512 | 480 |

All observed exact maxima lie in their stated
interval. The signed eight-channel summaries
resolve more individual plane scales while the
set of complete certified corners stays the same.
Thirty-two of the 92 complete cases have all-zero
source groups. We do not classify all those zero
values as compile-time-known padding. On the other
corners, exact scale for all nine planes is
established in 60 of 480 cases. Even at cohort
eight, the conservative upper exponent is one
step above the exact one in 1,100 observations,
two above in 351, and three above in 29.

Using the conservative exponent can still be legal
under a different downstream error budget. The
test does not measure that budget, matrix issue,
port traffic or end-to-end video quality. The data
come from Wan temporal-convolution inputs, using
a spatial transform on their archived early patches
for this observational test. They do not measure
the later plane-choice mechanism on SANA-Sprint.

```sh
python3 -B scripts/check_wan_horizontal_scale_bounds.py --output /tmp/wan-horizontal-bounds.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50816338468)
at `4753e8ca969ba3ff6fcb81f2deaa19c7024bd15f` produced
[result.json](result.json). The restored payload digest
was checked. It includes per-clip and per-call counts
and verifies the frozen source hashes.
