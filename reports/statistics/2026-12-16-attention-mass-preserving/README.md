# Finite-format mass compensation in attention tiles

The [source captures and receiver contract](../2026-12-16-attention-suffix-certificate)
use stored FP32 DINOv3 probability and value arrays. Replay 48 rows per
setting, tile lengths 64 and 256, UINT4 and UINT8 codes, and three
fixed tolerances relative to the head's maximum absolute value. A
probability row is an exact dyadic vector in a common integer unit
with enough trailing zeros for all tested scale widths. Each mode
normalizes its own receiving sum by its own mass. Every admitted
prefix is checked against an independent exact receiving product
and every exact future suffix in the established range model.

## What the compared representations can preserve

Both uncorrected controls use the smallest covering power-of-two
step. Nearest-even rounding treats each key independently.
Prefix rounding instead takes differences between successive
half-up rounded cumulative sums. It keeps all codes within the
same unsigned range and bounds the tile's mass defect in magnitude
by half of one step. Prefix rounding and value centering already
appear in the [earlier mass transfer comparison](../2026-12-04-attention-mass-transfer).

The remaining modes start from the same prefix codes. Let `M`
be the original tile mass, `C` its code sum and `s` its step.

- **Retuned scale.** Use the nearest 8- or 24-significand-bit
  representation of `M/C`. With fixed codes an exact finite
  binary scale exists precisely when the odd part of `C` divides
  `M`. A concrete floating format must additionally cover its
  exponent.
- **Selected value correction.** Add `(M - s C) V[j]` to the
  received numerator and adjust the mass by the same coefficient
  `M - s C`. The chosen key `j` is the first tile peak. If the
  correction is negative, the peak's code is nonzero and the
  correction is at most half a step in magnitude. This preserves
  nonnegative effective weights. The exact correction preserves
  the tile mass, and the 8- and 24-bit variants use a bounded
  significand. Update the three affected coefficient moments
  directly from the selected coefficient and its rounding error.

All modes use four groups and the same outward shift-based Cauchy
radius. At equal original and selected prefix masses only the
numerator-error interval is needed. The fallback handles unequal
masses with the rational suffix certificate. No method observes
the exact receiving output at its rounding decision.

## Results

The 1,392 tile instances before testing the three tolerances
include 400 all-zero padding tiles. Among 992 positive-mass
instances, 892 have no exact binary scale at any significand
width with the existing prefix codes. Only 68 of the 992 can
retune the scale exactly at 24 bits. The selected-value correction
is zero for 64 of the positive-mass tiles. Of the 928 with a
nonzero correction, 498 fit exactly in 24 significand bits.
The maximum required precision for a correction is 48 bits.
These widths describe exact dyadic representation with an
unrestricted exponent.

| Policy | Rounded keys, 4 bit | Rounded keys, 8 bit | Accepted tiles with equal prefix mass / accepted tiles |
|---|---:|---:|---:|
| Independent nearest-even | 98,668 | 164,748 | 1,392 / 3,206 |
| Prefix rounding | 96,413 | 161,853 | 1,392 / 3,138 |
| Retuned scale, 8-bit significand | 96,728 | 161,853 | 1,392 / 3,139 |
| Retuned scale, 24-bit significand | 96,733 | 161,853 | 1,400 / 3,140 |
| Selected correction, 8-bit significand | 96,157 | 161,848 | 1,392 / 3,133 |
| Selected correction, 24-bit significand | 96,029 | 161,848 | 2,227 / 3,131 |
| Exact selected correction | 95,965 | 161,848 | 3,130 / 3,130 |

Each bit width has 185,760 key instances, including padding.
Every policy passes the final check in all 576 row/settings.
The exact correction removes mass mismatch in every accepted
prefix. It admits more keys than the uncorrected prefix policy
in seven rows and fewer in twelve. Independent nearest-even
admits the most keys in aggregate at both widths. The reliable
gain here is the simpler equal-mass guard. A higher admission
rate would require better alignment of the correction with
receiving values.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49875958335)
also verifies 2,500 short integer controls for the code bounds,
finite scale criterion and one-key update. The
[archive index](index.json) binds the source, captures and log.
This replay does not execute native score exponentials or online
maximum updates. Whole-head value extrema are supplied as metadata.
The correction requires a selected value vector to stay available
or to be read again. It adds scalar metadata, an extra vector
multiply-add and a finite-precision accumulation requirement.
There is no physical latency, energy or full-model accuracy result.
