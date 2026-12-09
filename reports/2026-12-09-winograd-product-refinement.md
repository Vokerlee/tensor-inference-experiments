# Can completed F4 products make a later F2 refinement worthwhile?

The tested mechanism reuses common polynomial-coordinate products when a
completed 4×4 Winograd output region is refined into four 2×2 tiles. It is a
different operation from selecting F2 before execution. The screen reuses
48 saved SANA decoder operators, 16 regions each, with owned weights and no
new model execution or capture.

## Shared weights and reconstruction

Canonical kernel evaluations use points 0, +1, −1, infinity for F2 and add
+2, −2 for F4. Conventional kernel normalization moves into the inverse.
Thus the 16 common two-dimensional coordinates use identical prepared weights.
This changes finite arithmetic versus historical F2/F4 implementations.

For a common coordinate p, let v_L and v_R be transformed inputs from adjacent
F2 windows and v_4 the corresponding F4 input. The actual input rows satisfy

    v_4 = a_p v_L + b_p v_R,
    a = (4, −4, −4, 4), b = −a / 4.

The two-dimensional relation has four coefficient magnitudes 16, 4, 4, 1.
With common weights U, coarse product P and four fine products P_t satisfy
P = sum_t c_t P_t in real arithmetic. Three fine products therefore determine
the fourth. The retained coarse products can reduce a later F2 fallback from
64 new coordinate products to 48.

Independent quantization breaks exact recovery. Define the product relation
gap R = P_hat − sum_t c_t P_hat_t. If fine product j is reconstructed, its
discrepancy from independently computed P_hat_j is R / c_j, apart from finite
reconstruction arithmetic. The coefficient-16 corner is best conditioned;
all four corner choices were nevertheless measured.

A current-range POT INT8 counterexample already disproves exact recovery:
v_L = (0.25, 127), v_R = (0, 508), v_4 = 4v_L − v_R = (1, 0), U = (1, 1).
The independently quantized fine dot is 127; reconstruction gives 127.25.
This is an approximate refinement, not a way to reproduce arbitrary F2 codes.

## Arithmetic and independent checks

Both numerical modes use K128/N128 groups and FP64 products/inverse as offline
references. BF16 mode rounds transformed operands to BF16. POT INT8 mode
uses current row/K-group activation scales and prepared K/N-group weight
scales. It does not assume a native INT8 K256 mode or measure its timing.

The ordered version specifies first-axis then second-axis FP64 sums, including
zero terms. The independent audit uses separate quantization, matrix products
and additive output corrections. All 9216 region-error records match with
the original SSE comparison tolerance. A separate exact rational audit checks
96 one-dimensional convolution tensor coefficients and common input relations.

The first version and failed audits exposed a real arithmetic boundary:
at one saved source coordinate, separable and flattened FP64 sums lie on
opposite sides of a quantizer midpoint. Their hexadecimal values are
`0x1.b400000000000p+9` and `0x1.b400000000002p+9`; the correctly rounded exact
rational sum is `0x1.b400000000001p+9`. Decoded codes become 864 versus 880.
The exact fraction and complete diagnostic are preserved. Fixing an explicit
graph creates a defined comparison contract; it does not make reassociation
universally safe. This supports numerical-contract validation, not a new
general discontinuity theorem.

## Local reconstruction results

Aggregate relative L2 uses all recorded output elements and the same direct
FP64 references. These isolated-operator values do not predict final images.

| Mode | F2 control | F4 control | Reconstruct coefficient-16 corner | Other missing corners |
| --- | ---: | ---: | ---: | --- |
| BF16 | 0.001737701 | 0.002791642 | 0.001661563 | 0.003466318; 0.003472038; 0.012603591 |
| POT INT8 | 0.061369005 | 0.068408362 | 0.060944452 | 0.075327755; 0.074896533; 0.191366133 |

The favorable corner improves aggregate local reconstruction, but computing
F4 and then all refinements costs 84 coordinate products versus 64 for F2.
It is not a free precision improvement. Poor corner choices amplify errors.

## Even oracle fallback is insufficient at strict quality

For each region, the diagnostic accepts coarse output only if its SSE is at
most t times that region's F2 SSE. Otherwise it tries coefficient-16 refinement;
if that also fails, it computes the final missing fine products. This uses
the unavailable reference and is **an oracle**, not an implemented live guard.
t is a comparison setting, not an accepted application-quality threshold.

For fallback fraction p and subsequent full-repair fraction q, ideal coordinate
work is 36 + 48p + 16q. Naive fallback costs 36 + 64p; always-F2 costs 64.
With q = 0, reuse needs p < 7/12 to beat F2, versus p < 7/16 for naive fallback.
Across unequal operators, fractions must be weighted by their actual K/N work.

The table therefore counts streamed K128/N128 vectors: each region coordinate
is multiplied by ceil(C/128) ceil(O/128), where C and O are its input/output
channels. M is not padded. Both modes use this declared geometry.

| Mode / t | Coarse fallbacks / 768 | Further full repairs | Reuse vectors | Naive vectors | Always-F2 vectors |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / 1 | 740 | 392 | 776,864 | 817,408 | 524,288 |
| BF16 / 2 | 680 | 0 | 683,904 | 813,568 | 524,288 |
| BF16 / 4 | 649 | 0 | 679,104 | 807,168 | 524,288 |
| BF16 / 8 | 541 | 0 | 642,528 | 758,400 | 524,288 |
| INT8 / 1 | 740 | 275 | 733,536 | 817,408 | 524,288 |
| INT8 / 2 | 670 | 0 | 682,560 | 811,776 | 524,288 |
| INT8 / 4 | 581 | 0 | 642,576 | 758,464 | 524,288 |
| INT8 / 8 | 384 | 0 | 522,960 | 598,976 | 524,288 |

Only the relaxed INT8 t = 8 point reduces this vector count, by 1328 vectors,
before paying transforms, retained products, additional source reads, inverse
work, weight reloads and decision logic. Raw coordinate counts would misleadingly
suggest a larger saving because operators have different channel dimensions.
If the same decision were available before execution, preselected F2/F4 would
cost 36 + 28p and be stronger still. All such oracle counts are retained.

## Decision and prior-work boundary

Park this staged mechanism as a general compute-saving candidate for these
inputs: even unavailable reference selection loses at strict comparison
settings. No larger network campaign or hardware-energy claim is justified.
Retain the conditional product-reuse primitive, favorable reconstruction corner,
negative controls and arithmetic witness as supporting evidence.

[DWM](https://arxiv.org/html/2002.00552v1) decomposes kernels and strides;
[symbolic Winograd](https://apps.fz-juelich.de/jsc-pubsystem/aigaion/attachments/2020_accelerating_winograd_mazaheri.pdf-e01078754d22d494e15491dce0eeaf95.pdf)
already optimizes transform algebra.
[Platensor's primary abstract](https://2026.cgo.org/details/cgo-2026-papers/41/Progressive-Low-Precision-Approximation-of-Tensor-Operators-on-GPUs-Enabling-Greater)
describes tile-level precision exploration; its full refinement details remain
unknown. This focused search does not establish novelty or close all progressive
algorithms. No new algorithm or theorem is claimed as a PhD contribution here.

See the [complete evidence](statistics/2026-12-09-winograd-product-refinement/README.md)
for both versions, failed checks, executed sources and rerun requirements.
