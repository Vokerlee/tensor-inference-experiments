# Affine repair limits at the LTX RMSNorm input

This replay studies 105 paired regions from 20 LTX decoder convolutions
with the actual `conv1` to channelwise RMSNorm graph cut. Implicit im2col
and spatial Winograd use their distinct archived INT8 convolution outputs
and share the spatial FP64 reference. Both feed a binary64 implementation
of regularized RMSNorm. The FP32 return case uses the archived convolution
outputs directly. The INT4 and E2M1 cases add power-of-two covering casts
at the return boundary, per fixed N128 panel. These casts change the
carrier to RMSNorm while retaining the original convolution computation.

## Optimal late repair and finite calibration

For a candidate `y`, let `y + S` be the set of real preactivations attainable
by the allowed repair. After orthogonally splitting the fixed part of `y`
outside `S`, a single parameter describes the normalized length of the
variable part. For each such length, align the free component with the
reference projection onto `S`. Checking the two endpoints and the minimum
on the increasing branch of the derivative yields the exact real-arithmetic
infimum of normalized discrepancy. The evaluator solves this scalar
problem in binary64. In particular, if `y` is in `S`, the relative infimum
is the fraction of reference norm orthogonal to `S`.

The comparison allows arbitrary real gain and bias for each N128 panel,
or arbitrary real coordinate changes in one panel while holding the
others fixed. The single panel is chosen by candidate energy for every
site, with no reference information in that choice. Full replacement
with the exact reference panel gives a separate realized comparison.
The finite calibration fits a clamped FP32 gain and FP32 bias per panel
using site 0. It reuses these coefficients for the other 31 sites using
a separately rounded multiply and add. All pooled figures below score
only those 31 sites, including the unchanged baseline.

## Matched outcomes

Cells count passing regions out of 105. The number in parentheses
restricts the unrestricted single-panel action to the 65 regions with
more than one panel. The other 40 regions have only one N128 panel,
where unrestricted single-panel recovery includes the entire output.

| Return | Route | Relative RMS budget | Unchanged | Best all-panel gains and offsets | Best unrestricted single panel | First-site calibration |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | im2col | 1/256 | 25 | 25 | 104 (64) | 25 |
| FP32 | Winograd | 1/256 | 21 | 21 | 64 (24) | 21 |
| INT4 | im2col | 1/16 | 0 | 0 | 41 (1) | 0 |
| INT4 | Winograd | 1/16 | 0 | 0 | 41 (1) | 0 |
| E2M1 | im2col | 1/16 | 0 | 0 | 46 (6) | 0 |
| E2M1 | Winograd | 1/16 | 0 | 0 | 46 (6) | 0 |

At FP32 and `1/256`, overwriting the highest-energy panel with the
reference passes 64 of the 65 im2col regions and 23 of the 65 Winograd
regions with multiple panels. The latter is one fewer than the optimum
within the same unrestricted single-panel action. At INT4 or E2M1 and
`1/32`, arbitrary single-panel repair passes zero multi-panel regions.
For the first-site calibration, one exact wide site per region costs
one panel return for each 128 channels. In these captures that is 240
wide panel returns per route before gain and bias preparation. It changes
passing counts for neither route at the listed budgets. At FP32 and
`1/128`, the Winograd count goes from 85 to 84. On-site least-squares
fits with reference access and the same finite gain bounds provide a
separate oracle: that FP32 count is 86.

## Signed observers of an unreachable component

The per-panel affine action preserves the two-dimensional span of the
constant direction and the represented panel direction. A fixed bank
of mean-zero orthogonal Walsh vectors gives low-dimensional observations
of the reference and candidate. Inside the bank, project the observed
reference perpendicular to the observed candidate. This component is
orthogonal to the entire permitted affine repair span. The replay sums
its squared length over panels and divides by a conservative upper
reference norm squared. The resulting bound is weaker than the full
affine infimum but can exclude a repair without computing it.

At `1/32`, eight probes per panel exclude 84/105 INT4 regions for each
route and 86/105 E2M1 regions for each route. In the 65 multi-panel
regions, these counts are 44 and 46, respectively. Four probes exclude
61/62 INT4 and 34/36 E2M1 regions (im2col/Winograd). The eight-probe
test excludes no FP32 case at `1/256`. Reference observations and the
upper reference norm come from the archive. A physical implementation
can obtain fixed probes through prepared scalar contractions with the
input but still needs to pay for their acquisition and validate a causal
source of the upper norm. No speed or energy measurement is inferred.

## Verification

The [verification record](index.json) binds 29 frozen inputs and both
hosted logs. The [final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50183822206)
checks 163,922 numerical and geometry controls and 630 paired route,
return-format and region records. The probe extension preserves all
shared numerical fields from the first run.
