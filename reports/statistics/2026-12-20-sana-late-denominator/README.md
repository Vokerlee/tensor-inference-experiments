# Late admission after a centered attention GEMM

This experiment asks whether the denominator returned by a narrow matrix
multiplication makes an FP8 trial with BF16 repair competitive. The scope is a
linear-attention head cut and its output projection on the declared service
model. Controlled operands follow the SANA head geometry. The independent
archived post-softmax P/V rows have a different denominator dependency.

## Reproduce

Run `python scripts/sana_late_denominator_calendar.py --output /tmp/late-denominator.json`
with Python 3.12. The script reuses the centered-score and projection-bias
capsules in this repository. It verifies the projection capsule's input hash.
[GitHub Actions 50558204604](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50558204604)
ran the bounded CPU replay from the source snapshot tagged
`snapshot/sana-late-denominator-20261220`. [Result](result.json).

## Numerical decision

The early rule uses operand summaries and a lower bound on mass. The late
rules use the actual FP32 denominator, optionally with the largest absolute
component of the returned numerator. Each bounds absolute error against the
declared staged FP32 reference. The tolerance for each head is one
128th of its maximum absolute value operand. The oracle checks actual local
error at that same tolerance. It gives the minimum fallback set.
The finite replay checks all bounds on the selected inputs and checks the
BF16 fallback against the same local reference. Held counts are out of 96
per family. They do not measure end-to-end network quality.

| Held family | Early rule | Denominator | Denominator and peak | Oracle | BF16 |
|---|---:|---:|---:|---:|---:|
| Smooth | 72 | 86 | 96 | 96 | 96 |
| Balanced | 0 | 0 | 0 | 96 | 96 |
| Outlier | 78 | 93 | 95 | 96 | 96 |
| Small denominator | 0 | 3 | 47 | 48 | 96 |

The archived P/V control gives 4/48 for each rule and 39/48 for the oracle.
Here the denominator is a sum of the coded P row. Summing that row during
encoding in the same order gives exactly the value returned by the modeled
dot product with ones. The late denominator supplies no additional information
in this mapping. The archiving experiment tests this dependency and the local
quality comparison. It does not time the native execution.

## Service model

The 32/128/256 B-per-tick profile gives 541,328 ticks for the best shared
static BF16 control through the projection. Preapproved folded FP8 is
531,579, leaving 9,749 ticks for admission and recovery. Each row emits a
full physical packet regardless of the number of failed heads in it.
The retry phase compares fixed triples, dynamic groups of up to three
failed heads and individual heads. It charges score reads, query gathers,
row identifiers, packing, array programming, full matrix issue and result
packets, division and output writes. The original operands are assumed
available in backing without a new write. The late detector, group
construction and a full quality check after the projection are unpriced.

| Geometry at narrow DMA | Oracle retry | Denominator retry | Denominator and peak retry |
|---|---:|---:|---:|
| Smooth | 531,579 | 549,903 | 531,579 |
| Balanced | 531,579 | 656,659 | 656,659 |
| Outlier | 531,579 | 537,116 | 533,670 |
| Small denominator | 595,219 | 655,385 | 602,969 |
| Mixed heads | 547,897 | 605,561 | 581,362 |

The mixed layout uses 36 heads at 1,024 query rows with recurring held
operands and interleaved families. Even perfect row selection loses under
this separate retry phase. Smooth and outlier leave headroom only under
the stated preexisting-backing and guard-cost assumptions. On both wider
profiles, preapproved FP8 already loses without retry.

If admission requires writing a fresh 2,511,360-byte exact shadow to
backing, that write and the original narrow DMA inventory impose a floor of
560,345 ticks through the folded projection, even before repair. This floor
assumes that inventory and a dependency between the attention and
projection phases. Argument-resident windows of 64, 128 and 256 rows fit
the stated operand and result capacity allowances. Reported window floors
retain the original query transfer inventory and reprogram both granularities
as required by the specified group schedule. They omit dependency-constrained
arbitration, so there is no feasible window calendar implied by those floors.

This rules out making a fresh backing copy on the tested path. A resident
or already-retained operand can support a different decision. The independent
P/V control supplies a second check before pricing such a mechanism:
the observation must disclose something that was unavailable before issue.
