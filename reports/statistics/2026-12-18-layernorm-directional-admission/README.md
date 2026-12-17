# Directional admission for an early FP8 LayerNorm projection

This replay extends the [early LayerNorm projection audit](../2026-12-18-layernorm-early-projection).
The 36 captured K384/N96 operand rows use an imposed LayerNorm and a fixed,
prepared W8 matrix from the ConvNeXt archives. The remaining 38 rows are
constructed or frozen-operand controls. The reference centers the decoded
source before projecting it with the same weights. The early path rounds the
anchored activation to E4M3, projects it and corrects for the late mean.
The principal contract allows one FP32 port rounding and exact late correction.
A separate finite variant budgets FP32 moment accumulation, gain bounds, and
the late vector correction. Neither variant certifies a native ordered matrix
accumulation contract.

## Signed checks and their cost

The prepared dyadic output frame has verified lower and upper Gram bounds.
Input probes measure signed coordinates of the projected activation residual.
A diagonal majorant bounds the unobserved energy after deducting a conservative
contribution from observed coordinates. Output probes and a precompiled mean
direction support a quadratic relative-error test. The signed test uses the
cross term between the observed residual and represented output. The scalar
test uses only a residual radius. INT16 coefficients are scaled and their
deviation from the ideal coefficients is charged outward. The frame
normalization constants are included in both tests.

At relative tolerance `1/32`, 35 of the 36 captured FP8 rows pass on both
realized paths. This table counts verified admissions. Ideal and INT16 probes
give identical captured counts.

| Directions | Scalar, unknown mean | Signed, unknown mean | Scalar, known mean | Signed, known mean | Finite signed | Projection products |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0  | 0  | 0  | 0  | 0  | 0  | 0 |
| 8  | 0  | 0  | 0  | 0  | 0  | 3,840 |
| 16 | 0  | 0  | 2  | 3  | 2  | 7,680 |
| 32 | 1  | 1  | 4  | 4  | 4  | 15,360 |
| 64 | 5  | 6  | 8  | 9  | 8  | 30,720 |
| 96 | 31 | 31 | 31 | 35 | 31 | 46,080 |

The products column counts only `rank * (384 + 96)` per row. It excludes
reductions, memory, mean direction and data dependencies. A full useful
K384/N96 projection is 36,864 products. Near-complete admission with these
dense probes therefore comes with substantial work. The small exact control
checks 2,430 cases, including 874 admissible cases.

## How much information the observations carry

For each of the 35 passing captured rows, rational reflections preserve the
input residual norm and its inner products with the all-ones vector, original
FP8 operand and all retained ideal and INT16 probe vectors. Holding that FP8
operand fixed preserves the mean, variance and represented output in the
relaxed model. The bounded search produces an out-of-tolerance alternative
with the same summary in 31 rows at zero probes, 14 at four and 8 at eight.
It finds no alternative that also preserves the full FP8 encoder cells,
scales, and anchor selection. The summary witnesses apply to the relaxed
model, where the residual is permitted to leave the cells of the fixed
operand. The search gives no guarantee of sufficiency within those cells.

## Using the same LHS issue budget for a wider tail

On K384, a K256 FP8 prefix and K128 BF16 tail use two nominal 256 B LHS
issues, matching the two FP8 issues of the padded baseline. This control uses
the same decoded-real weights and one port round after the combined projection.
The median exact-correction relative discrepancy decreases from 2.112% to
1.861%. Both choices pass in 35 of 36 captured rows at `1/32`. The mixed
route's no-probe tail-conditioned certificate still admits none, even with
known mean. These counts describe the LHS interface only. RHS packing,
mode changes, native ordered accumulation, latency and energy need separate
service and numerical contracts.

## Verification

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50177162778)
and [archive index](index.json) preserve the full result, logs and 30 frozen
input identities. The first successful version agrees with all common fields
of the final replay. The intermediate version failed in the reflection
gradient calculation because of an incorrect matrix orientation. The final
version corrects it, runs both added controls and preserves the earlier results.
